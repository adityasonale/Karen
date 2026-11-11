import json

from langchain_core.messages import RemoveMessage

from ..state import GraphState
from .registry import agent_routes, supervisor_agent_list, untrusted_routes
from llm.completions import plan_actions
from utils import strip_code_fences, wrap_untrusted
from utils.logger import get_logger

logger = get_logger(__name__)


# Hard guard against a runaway loop (independent of the graph recursion_limit).
_MAX_STEPS = 8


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

    def __init__(self, memory):
        self.memory = memory              # memory.Memory
        # Agent list comes from the registry (orchestrator/agents/registry.py)
        self._agent_names = list(agent_routes())
        self._agents_formatted = supervisor_agent_list()
        # Routes whose output originates from untrusted external content
        self._untrusted_routes = untrusted_routes()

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
        if route in self._agent_names:
            return self._step(state)

        # Anything else (e.g. a stale "complete") — nothing to do.
        return state

    # First entry: plan

    def _plan(self, state: GraphState) -> GraphState:
        response = plan_actions(state["query"], self._agents_formatted, self.memory.recent(3))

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
            if state.get("route") in self._untrusted_routes:
                state["untrusted_context"] = True
        state["agent_results"] = results

        # Log that step as an episode (episodic memory). Its ToolMessages are
        # still in `messages` here; _dispatch clears them for the next agent.
        self.memory.record_step(
            agent=state.get("route"),
            task=state.get("step_task") or state.get("original_query", ""),
            messages=state.get("messages", []),
            response=last,
            speaker_id=(state.get("speaker") or {}).get("id"),
            thread_id=state.get("thread_id"),
        )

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
        state["step_task"] = task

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
        # Clear the last agent's reply (already collected by _step), so an agent
        # that sets no response can't have the previous one collected again.
        state["response"] = ""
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
        text = strip_code_fences(raw)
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
            if agent in self._agent_names:
                plan.append({"agent": agent, "task": task})

        if not plan:
            fallback = self._agent_names[0]
            logger.warning("[Supervisor] no valid agents parsed from %r — falling back to %s", raw, fallback)
            plan = [{"agent": fallback, "task": original_query}]

        return plan
