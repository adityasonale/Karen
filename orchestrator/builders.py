from langgraph.graph import StateGraph, END

from .state import GraphState
from .agents.router import RouterAgent
from .agents.supervisor import SupervisorAgent
from .agents.conversation import ConversationAgent
from .agents.reminder import ReminderAgent
from .checkpoint import get_checkpointer


class GraphBuilder:
    def __init__(self, router: RouterAgent, supervisor: SupervisorAgent, conversation: ConversationAgent, reminder: ReminderAgent):
        self.router = router
        self.supervisor = supervisor
        self.conversation = conversation
        self.reminder = reminder

    def build_graph(self, prod=False, mode='online'):
        checkpointer = get_checkpointer()

        builder = StateGraph(GraphState)

        builder.add_node("router", self.router.router_node)
        builder.add_node("supervisor", self.supervisor.supervisor_node)
        builder.add_node("action_handler", self.build_action_handler_graph(checkpointer))

        if mode == 'online':
            builder.add_node("conversation_graph", self.build_online_graph(checkpointer))
        else:
            builder.add_node("conversation_graph", self.build_api_graph(checkpointer))

        builder.set_entry_point("router")
        builder.add_edge("router", "supervisor")

        builder.add_conditional_edges(
            "supervisor",
            lambda state: state.get("route", "conversation"),
            {
                "conversation":   "conversation_graph",
                "action":         "action_handler",
                "reminder":       "action_handler",
                "general_action": "action_handler",
            }
        )

        builder.add_edge("action_handler", END)
        builder.add_edge("conversation_graph", END)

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
        builder.set_entry_point("reminder_graph")

        # When more action types are added:
        #   builder.add_conditional_edges("route_action", lambda s: s["route"], {...})

        builder.set_finish_point("reminder_graph")
        return builder.compile(checkpointer=checkpointer)

    def build_reminder_graph(self, checkpointer):
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.reminder.agent_node)
        builder.add_node("tools", self.reminder.tool_node)
        builder.add_node("finalize", self.reminder.finalize_node)
        builder.set_entry_point("agent")
        builder.add_conditional_edges(
            "agent",
            self.reminder.should_continue,
            {
                "tools": "tools",
                "end":   END,
            }
        )
        # After tool executes, finalize reads the result and ends — no LLM loop back
        builder.add_edge("tools", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=checkpointer)
