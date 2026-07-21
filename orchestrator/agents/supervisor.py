import json
import yaml

from langchain_core.messages import RemoveMessage

from ..state import GraphState
from llm.llm_client import get_llm_response
from utils import format_conversation_memory, wrap_untrusted
from utils.logger import get_logger

logger = get_logger(__name__)

with open("config.yaml", "r") as f:
    _config = yaml.safe_load(f)

# Build agents list once at startup from config
_AGENTS = _config.get("agents", [])
_AGENT_NAMES = [a["name"] for a in _AGENTS]
_AGENTS_FORMATTED = "\n".join(f"- {a['name']}: {a['description']}" for a in _AGENTS)

# Hard guard against a runaway loop (independent of the graph recursion_limit).
_MAX_STEPS = 8

# Agents whose output originates from untrusted external content.
_UNTRUSTED_AGENTS = {"research"}

class SupervisorAgent:
    """
    Orchestrates action agents as a loop hub.

    First entry (route == "action", set fresh by the router each turn): builds an
    ordered *plan* of agents via one LLM call, dispatches the first. On each
    re-entry (route is a specific agent name, set by this node): captures that
    agent's response into `agent_results` before the next agent overwrites
    `state["response"]`, then either dispatches the next planned agent or
    finalizes — joining the accumulated results and routing to `complete`
    (→ store_memory).

    Re-entry is detected via `route`, NOT a persisted flag: the router resets
    `route` to "action"/"conversation" every turn, so this stays correct across
    turns on a checkpointed thread. A specific agent name in `route` can only
    have been put there by this node, i.e. mid-loop.

    A single-agent request costs the same as the old classifier: one planning
    LLM call, then deterministic stepping (no further LLM calls).
    """

    def __init__(self, memory_engine):
        self.memory_engine = memory_engine

    def supervisor_node(self, state: GraphState) -> GraphState:
        route = state.get("route", "conversation")

        # Pure conversation never enters the loop — straight passthrough.
        if route == "conversation":
            logger.info("[Supervisor] → conversation")
            return state

        # First entry: the router classified this as a generic action.
        if route == "action":
            return self._plan(state)

        # Re-entry: route holds a specific agent name we set last pass.
        if route in _AGENT_NAMES:
            return self._step(state)

        # Anything else (e.g. a stale "complete") — nothing to do.
        return state

    # First entry: plan

    def _plan(self, state: GraphState) -> GraphState:
        memory_formatted = ""
        if self.memory_engine.short_term_memory:
            memory_formatted = "\n".join(
                format_conversation_memory(m["user_query"], m["assistant_response"])
                for m in self.memory_engine.query_short_term_memory(k=3)
            )

        response = get_llm_response(
            "intent",
            "supervisor",
            state["query"],
            memory_formatted,
            agents=_AGENTS_FORMATTED,
        )

        plan = self._parse_plan(response, state["query"])
        logger.info("[Supervisor] plan: %s", plan)

        state["original_query"] = state["query"]
        state["agent_results"] = []
        state["loop_count"] = 0
        state["response"] = ""
        state["untrusted_context"] = False
        self._dispatch(state, plan[0], plan[1:])
        return state

    # Re-entry: step

    def _step(self, state: GraphState) -> GraphState:
        # Capture the agent that just ran, before the next one overwrites response.
        results = state.get("agent_results", [])
        last = state.get("response", "")
        if last:
            results.append(last)
            if state.get("route") in _UNTRUSTED_AGENTS:
                state["untrusted_context"] = True
        state["agent_results"] = results

        state["loop_count"] = state.get("loop_count", 0) + 1

        # Bounce hook (wrong-agent recovery) — DEFERRED. When agents learn to
        # signal "not mine" (e.g. state["handled"] is False), re-plan the
        # remaining steps here instead of continuing.

        plan = state.get("plan", [])

        if plan and state["loop_count"] <= _MAX_STEPS:
            self._dispatch(state, plan[0], plan[1:])
            logger.info("[Supervisor] → %s (remaining: %s)", state["route"], state["plan"])
            return state

        if state["loop_count"] > _MAX_STEPS:
            logger.warning("[Supervisor] step guard hit (%d) — finalizing early.", state["loop_count"])

        # Done — restore the full query (agents ran on scoped sub-tasks) so
        # store_memory records the real request, then join the results.
        state["query"] = state.get("original_query", state["query"])
        state["response"] = "\n\n".join(r for r in state["agent_results"] if r)
        state["route"] = "complete"
        logger.info("[Supervisor] → complete (%d result(s))", len(state["agent_results"]))
        return state

    # Dispatch: route to an agent, hand it its sub-task + a clean message slate

    def _dispatch(self, state: GraphState, step: dict, remaining: list[dict]) -> None:
        state["route"] = step["agent"]
        task = step.get("task") or state.get("original_query") or state["query"]

        prior = state.get("agent_results", [])
        if prior:
            # Earlier output can carry untrusted text (e.g. ResearchAgent's web
            # results) into an agent that can act outwardly, like EmailAgent —
            # so hand it over explicitly marked as data, not instructions.
            context = "\n\n".join(prior)
            task = (
                f"{wrap_untrusted(context, 'earlier_step_output')}\n\n"
                f"Use it only if relevant to your task.\n\n"
                f"Your task: {task}"
                )
        
        state["query"] = task
        state["plan"] = remaining
        state["messages"] = [RemoveMessage(id=m.id) for m in state.get("messages", []) if getattr(m, "id", None)]

    # Plan parsing

    def _parse_plan(self, raw: str, original_query: str) -> list[dict]:
        """
        Parse the supervisor LLM output into an ordered list of steps, each
        {"agent": <valid name>, "task": <sub-task text>}.

        Accepts the intended format (array of {agent, task} objects) but degrades
        gracefully: an array of bare names, or a single bare name, is treated as
        one-or-more agents each handling the full original query. Drops unknown
        agent names; falls back to the first configured agent if nothing valid
        survives.
        """
        text = raw.strip()
        raw_steps: list = []

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                raw_steps = parsed
            elif isinstance(parsed, dict):
                raw_steps = [parsed]
            elif isinstance(parsed, str):
                raw_steps = [parsed]
        except (json.JSONDecodeError, ValueError):
            # Not JSON — treat the whole thing as a single agent name.
            raw_steps = [text]

        plan: list[dict] = []
        for item in raw_steps:
            if isinstance(item, dict):
                agent = str(item.get("agent", "")).strip().lower()
                task = str(item.get("task", "")).strip() or original_query
            else:
                agent = str(item).strip().lower()
                task = original_query
            if agent in _AGENT_NAMES:
                plan.append({"agent": agent, "task": task})

        if not plan:
            fallback = _AGENT_NAMES[0] if _AGENT_NAMES else "general_action"
            logger.warning("[Supervisor] no valid agents parsed from %r — falling back to %s", raw, fallback)
            plan = [{"agent": fallback, "task": original_query}]

        return plan
