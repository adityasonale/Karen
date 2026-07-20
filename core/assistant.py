from langgraph.types import Command

from orchestrator.agents import RouterAgent, SupervisorAgent, ConversationAgent, ReminderAgent, ResearchAgent, MCPStatusAgent, EmailAgent, MemoryAgent, MusicAgent
from orchestrator.builders import GraphBuilder
from llm.llm_service import create_chat_model


class VirtualAssistant:
    """core assistant engine"""

    def __init__(self, container):
        self.container = container
        self.graph = self._build_graph()

    def _build_graph(self):
        router = RouterAgent(
            memory_engine=self.container.memory_engine,
        )
        supervisor = SupervisorAgent(memory_engine=self.container.memory_engine)
        conversation = ConversationAgent(
            retriever=self.container.retriever,
            memory_engine=self.container.memory_engine,
            speaker=self.container.speaker,
            similarity_threshold=self.container.config['similarity_threshold'],
        )

        # Agents
        reminder = ReminderAgent(llm=create_chat_model(model="qwen/qwen3.6-27b"))
        research = ResearchAgent(llm=create_chat_model())
        mcp_status = MCPStatusAgent(mcp_client=self.container.mcp_client)
        memory = MemoryAgent(self.container.memory_engine, self.container.thread_worker)

        email_tools = [t for t in self.container.mcp_tools if "email" in t.name.lower()]
        email = EmailAgent(llm=create_chat_model(), tools=email_tools)

        _MUSIC_TOOL_NAMES = {
            "veronica__search_track",
            "veronica__play",
            "veronica__pause",
            "veronica__next_track",
            "veronica__add_to_queue",
            "veronica__now_playing",
        }
        music_tools = [t for t in self.container.mcp_tools if t.name in _MUSIC_TOOL_NAMES]
        music = MusicAgent(llm=create_chat_model(), tools=music_tools)

        return GraphBuilder(router, supervisor, conversation, reminder, research, mcp_status, email, memory, music).build_graph(mode=self.container.mode)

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
