from langgraph.graph import StateGraph, END, START
from .state import GraphState
from .agents.router import RouterAgent
from .agents.supervisor import SupervisorAgent
from .agents.conversation import ConversationAgent
from .agents.memory import MemoryAgent
from .agents.base import ActionAgent
from .checkpoint import get_checkpointer


class GraphBuilder:
    def __init__(
        self,
        router: RouterAgent,
        supervisor: SupervisorAgent,
        conversation: ConversationAgent,
        memory: MemoryAgent,
        actions: list[ActionAgent],
    ):
        self.router       = router
        self.supervisor   = supervisor
        self.conversation = conversation
        self.memory       = memory
        self.actions      = actions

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
    # Action subgraph — generated from the agent registry
    # ------------------------------------------------------------------

    def build_action_handler_graph(self, checkpointer):
        """
        One node per registered agent ("<name>_graph"), entered by the route the
        supervisor set. An agent's extra_routes point at that same node.
        """
        builder = StateGraph(GraphState)
        route_map = {}
        for agent in self.actions:
            node = f"{agent.name}_graph"
            builder.add_node(node, agent.build(checkpointer))
            builder.add_edge(node, END)
            for route in agent.routes():
                route_map[route] = node

        builder.add_conditional_edges(START, lambda s: s["route"], route_map)
        return builder.compile(checkpointer=checkpointer)
