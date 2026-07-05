from orchestrator.agents import RouterAgent, SupervisorAgent, ConversationAgent, ReminderAgent, ResearchAgent, MCPStatusAgent, EmailAgent, MemoryAgent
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

        return GraphBuilder(router, supervisor, conversation, reminder, research, mcp_status, email, memory).build_graph(mode=self.container.mode)

    def run(self, query: str, thread_id: str = "session-001"):
        return self.graph.invoke(
            {"query": query},
            config={"configurable": {"thread_id": thread_id, "recursion_limit": 10}}
        )
