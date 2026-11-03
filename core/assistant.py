from langgraph.types import Command

from orchestrator.agents import RouterAgent, SupervisorAgent, ConversationAgent, MemoryAgent
from orchestrator.agents.registry import ACTION_AGENTS
from orchestrator.builders import GraphBuilder
from core.capabilities import CapabilityCatalog


class VirtualAssistant:
    """core assistant engine"""

    def __init__(self, container):
        self.container = container
        self.graph = self._build_graph()

    def _build_graph(self):
        # What Karen can do, rendered live from the agents + MCP tools (core/capabilities.py)
        capabilities = CapabilityCatalog(
            mcp_tool_registry=self.container.mcp_tool_registry,
            mcp_servers=[s["name"] for s in self.container.config.get("mcp_servers") or []],
        )

        router = RouterAgent(
            memory_engine=self.container.memory_engine,
            capabilities=capabilities,
        )
        supervisor = SupervisorAgent(memory_engine=self.container.memory_engine)
        conversation = ConversationAgent(
            retriever=self.container.retriever,
            memory_engine=self.container.memory_engine,
            capabilities=capabilities,
            similarity_threshold=self.container.config['similarity_threshold'],
        )

        memory = MemoryAgent(self.container.memory_engine, self.container.thread_worker)

        # Action agents: each builds itself from the container (see agents/registry.py)
        actions = [agent.from_container(self.container) for agent in ACTION_AGENTS]

        return GraphBuilder(router, supervisor, conversation, memory, actions).build_graph()

    def run(self, query: str, thread_id: str = "session-001") -> dict:
        """
        Single entrypoint for every interface (CLI/Discord/API). Handles the
        invoke-vs-resume decision and interrupt detection here, once, so
        interfaces never need to know about Command, config, or checkpointing —
        they just pass text in and get {pending, question, response, route} back.
        """
        # recursion_limit is read at the config top level (not under
        # "configurable"). Raised from the old 10 because the supervisor loop
        # adds a supervisor+action_handler round-trip per planned agent; the
        # real bound on planned steps is _MAX_STEPS in SupervisorAgent.
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

        state = self.graph.get_state(config)
        if state.next:
            # Thread is paused on an interrupt — this query is the answer to it
            result = self.graph.invoke(Command(resume=query), config=config)
        else:
            result = self.graph.invoke({"query": query}, config=config)

        if result.get("__interrupt__"):
            question = result["__interrupt__"][0].value.get("question", "Approve this action? (yes/no)")
            return {"pending": True, "question": question, "response": "", "route": result.get("route", "conversation")}

        return {"pending": False, "question": None, "response": result.get("response", ""), "route": result.get("route", "conversation")}
