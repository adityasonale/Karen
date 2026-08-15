from langgraph.graph import StateGraph, END, START
from .state import GraphState, ResearchAgentState
from .agents.router import RouterAgent
from .agents.supervisor import SupervisorAgent
from .agents.conversation import ConversationAgent
from .agents.reminder import ReminderAgent
from .agents.research import ResearchAgent
from .agents.mcp_status import MCPStatusAgent
from .agents.email import EmailAgent
from .agents.memory import MemoryAgent
from .agents.music import MusicAgent
from .agents.coding import CodingAgent
from .checkpoint import get_checkpointer

from .wrappers import ResearchAgentWrapper


class GraphBuilder:
    def __init__(
        self,
        router: RouterAgent,
        supervisor: SupervisorAgent,
        conversation: ConversationAgent,
        reminder: ReminderAgent,
        research: ResearchAgent,
        mcp_status: MCPStatusAgent,
        email: EmailAgent,
        memory: MemoryAgent,
        music: MusicAgent,
        code: CodingAgent
    ):
        self.router       = router
        self.supervisor   = supervisor
        self.conversation = conversation
        self.reminder     = reminder
        self.research     = research
        self.mcp_status   = mcp_status
        self.email        = email
        self.memory       = memory
        self.music        = music
        self.code         = code

    def build_graph(self, prod=False, mode='online'):
        checkpointer = get_checkpointer()

        builder = StateGraph(GraphState)

        builder.add_node("router",     self.router.router_node)
        builder.add_node("supervisor", self.supervisor.supervisor_node)
        builder.add_node("action_handler", self.build_action_handler_graph(checkpointer))
        builder.add_node("store_memory", self.memory.store_node)

        if mode == 'online':
            builder.add_node("conversation_graph", self.build_online_graph(checkpointer))
        else:
            builder.add_node("conversation_graph", self.build_api_graph(checkpointer))

        builder.set_entry_point("router")
        builder.add_edge("router", "supervisor")

        def supervisor_branch(state):
            route = state.get("route", "conversation")
            if route == "conversation":
                return "conversation"
            if route == "complete":
                return "complete"
            return "action"

        builder.add_conditional_edges(
            "supervisor",
            supervisor_branch,
            {
                "conversation": "conversation_graph",
                "complete":     "store_memory",
                "action":       "action_handler",
            }
        )

        # Loop: after an agent runs, control returns to the supervisor, which
        # dispatches the next planned agent or routes to "complete" → store_memory.
        builder.add_edge("action_handler",     "supervisor")
        builder.add_edge("conversation_graph", "store_memory")
        builder.add_edge("store_memory", END)

        return builder.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------
    # Conversation subgraphs
    # ------------------------------------------------------------------

    def build_base_graph(self):
        builder = StateGraph(GraphState)
        builder.add_node("similarity_search", self.conversation.similarity_search_node)
        builder.add_node("generate_response", self.conversation.llm_chain_node)
        builder.set_entry_point("similarity_search")
        builder.add_edge("similarity_search", "generate_response")
        return builder

    def build_online_graph(self, checkpointer):
        builder = self.build_base_graph()
        builder.add_node("speak_response", self.conversation.speak_node)
        builder.add_edge("generate_response", "speak_response")
        builder.set_finish_point("speak_response")
        return builder.compile(checkpointer=checkpointer)

    def build_api_graph(self, checkpointer):
        builder = self.build_base_graph()
        builder.add_node("return_response", self.conversation.return_response_node)
        builder.add_edge("generate_response", "return_response")
        builder.set_finish_point("return_response")
        return builder.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------
    # Action subgraphs
    # ------------------------------------------------------------------

    def build_action_handler_graph(self, checkpointer):
        builder = StateGraph(GraphState)
        builder.add_node("reminder_graph", self.build_reminder_graph(checkpointer))
        builder.add_node("research_node", ResearchAgentWrapper(self.build_research_graph(checkpointer)))
        builder.add_node("mcp_status_node", self.mcp_status.check_node)
        builder.add_node("email_graph", self.build_email_graph(checkpointer))
        builder.add_node("music_graph",  self.build_music_graph(checkpointer))
        builder.add_node("code_graph", self.build_coding_graph(checkpointer))

        # Route at entry based on state["route"] set by the supervisor
        builder.add_conditional_edges(
            START,
            lambda s: s.get("route", "reminder"),
            {
                "reminder": "reminder_graph",
                "research": "research_node",
                "general_action": "reminder_graph",
                "mcp_status": "mcp_status_node",
                "email": "email_graph",
                "music": "music_graph",
                "code": "code_graph"
            }
        )

        builder.add_edge("reminder_graph", END)
        builder.add_edge("research_node",  END)
        builder.add_edge("mcp_status_node", END)
        builder.add_edge("email_graph", END)
        builder.add_edge("music_graph", END)
        builder.add_edge("code_graph", END)

        return builder.compile(checkpointer=checkpointer)

    def build_reminder_graph(self, checkpointer):
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.reminder.agent_node)
        builder.add_node("tools", self.reminder.tool_node)
        builder.add_node("extract", self.reminder.extract_response)
        builder.set_entry_point("agent")
        builder.add_conditional_edges(
            "agent",
            self.reminder.should_continue,
            {
                "tools": "tools",
                "end":   "extract",
            }
        )
        # After tool executes, finalize reads the result and ends — no LLM loop back
        builder.add_edge("tools", "agent")
        builder.add_edge("extract", END)
        return builder.compile(checkpointer=checkpointer)

    def build_research_graph(self, checkpointer):
        builder = StateGraph(ResearchAgentState)
        builder.add_node("supervisor", self.research.supervisor_node)
        builder.add_node("search",     self.research.search_node)
        builder.add_node("synthesize", self.research.synthesize_node)

        builder.set_entry_point("supervisor")
        builder.add_conditional_edges(
            "supervisor",
            self.research.route,
            {
                "search": "search",
                "synthesize": "synthesize",
            }
        )
        builder.add_edge("search", "supervisor")  # loop back for next iteration
        builder.add_edge("synthesize", END)

        return builder.compile(checkpointer=checkpointer)
    
    def build_email_graph(self, checkpointer):
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.email.agent_node)
        builder.add_node("confirm", self.email.confirm_node)
        builder.add_node("tools", self.email.tools_node)
        builder.add_node("extract", self.email.extract_response)
        builder.add_node("ask", self.email.ask_node)
        
        builder.set_entry_point("agent")
        builder.add_conditional_edges(
            "agent",
            self.email.should_continue,
            {   
                "ask": "ask",
                "tools": "confirm", # gate before execution
                "end":   "extract",
            }
        )

        # confirm has no static out-edge - It returns Command(goto="tools"/"agent")
        builder.add_edge("tools", "agent")
        builder.add_edge("extract", END)
        return builder.compile(checkpointer=checkpointer)
    
    def build_music_graph(self, checkpointer):
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.music.agent_node)
        builder.add_node("tools", self.music.tools_node)
        builder.add_node("extract", self.music.extract_response)

        builder.set_entry_point("agent")
        builder.add_conditional_edges(
            "agent",
            self.music.should_continue,
            {
                "tools": "tools",
                "end": "extract",
            }
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("extract", END)
        return builder.compile(checkpointer=checkpointer)

    def _build_research_wrapper(self, research_graph):
        """
        Bridges GraphState → ResearchAgentState → GraphState.
        Invokes the compiled research subgraph and writes the answer
        back into state["response"] for the CLI / API layer to consume.
        """
        def research_wrapper_node(state: GraphState) -> dict:
            result = research_graph.invoke({
                "query":          state["query"],
                "iteration":      0,
                "max_iterations": 3,
                "answer":         "",
            })
            return {"response": result.get("answer", "I couldn't find an answer to that.")}

        return research_wrapper_node

    def build_coding_graph(self, checkpointer):
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.code.agent_node)
        builder.add_node("tools", self.code.tool_node)
        builder.set_entry_point("agent")
        builder.add_conditional_edges(
            "agent", 
            self.code.should_continue,
            {
                "tools": "tools",
                "end": END
            }
        )

        builder.add_edge("tools", "agent")
        return builder.compile(checkpointer=checkpointer)
