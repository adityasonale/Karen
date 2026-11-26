from langgraph.types import Command

from orchestrator.agents import MemoryAgent
from orchestrator.loop import LoopAgent
from core.capabilities import CapabilityCatalog
from llm.client import llm_session


class VirtualAssistant:
    """core assistant engine"""

    def __init__(self, container):
        self.container = container
        self.graph = self._build_graph()

    def _build_graph(self):
        # What Karen can do, rendered live from the MCP tools (core/capabilities.py)
        capabilities = CapabilityCatalog(
            mcp_tool_registry=self.container.mcp_tool_registry,
            mcp_servers=[s["name"] for s in self.container.config.get("mcp_servers") or []],
        )
        # One agent loop over every tool (orchestrator/loop.py)
        loop = LoopAgent.from_container(self.container, capabilities)
        return loop.build_graph(MemoryAgent(self.container.memory))

    def run(self, query: str, thread_id: str = "session-001", speaker_id: str | None = None) -> dict:
        """
        Single entrypoint for every interface (CLI/Discord/API). Handles the
        invoke-vs-resume decision and interrupt detection here, once, so
        interfaces never need to know about Command, config, or checkpointing —
        they just pass text in and get {pending, question, response, route} back.

        `speaker_id` says who is talking (core/identity.py). Interfaces that
        can't tell leave it out and get the default speaker (the owner); an
        unknown id becomes a guest. A resumed run keeps the speaker it started with.
        """
        # recursion_limit is read at the config top level (not under
        # "configurable"). Each tool round is agent → gate → tools; the real
        # bound is _MAX_TOOL_ROUNDS in orchestrator/agents/base.py.
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

        with llm_session(thread_id):
            return self._run(query, thread_id, speaker_id, config)

    def _run(self, query: str, thread_id: str, speaker_id: str | None, config: dict) -> dict:
        state = self.graph.get_state(config)
        # Resume only when a node is actually waiting on interrupt(). `state.next`
        # alone isn't enough: a run that crashed (e.g. GraphRecursionError) also
        # leaves pending nodes, and resuming it would treat this new query as the
        # answer to a question nobody asked. Fresh input starts a new run instead.
        if any(task.interrupts for task in state.tasks):
            # Thread is paused on an interrupt — this query is the answer to it
            result = self.graph.invoke(Command(resume=query), config=config)
        else:
            speaker = self.container.profiles.get(speaker_id)
            result = self.graph.invoke({"query": query, "speaker": speaker.as_state(), "thread_id": thread_id}, config=config)

        if result.get("__interrupt__"):
            question = result["__interrupt__"][0].value.get("question", "Approve this action? (yes/no)")
            return {"pending": True, "question": question, "response": "", "route": result.get("route", "conversation")}

        return {"pending": False, "question": None, "response": result.get("response", ""), "route": result.get("route", "conversation")}
