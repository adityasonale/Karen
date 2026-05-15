from ..state import GraphState
from llm.llm_client import get_llm_response
from utils import format_conversation_memory


class RouterAgent:
    def __init__(self, memory_engine):
        self.memory_engine = memory_engine

    def router_node(self, state: GraphState) -> GraphState:
        query = state["query"]
        memory_formatted = ""

        if self.memory_engine.short_term_memory:
            last = self.memory_engine.short_term_memory[-1]
            memory_formatted = format_conversation_memory(
                last['user_query'], last['assistant_response']
            )

        response = get_llm_response(
            "intent",
            "router",
            query,
            memory_formatted,
        )

        route = response.strip().lower()
        if route not in ("conversation", "reminder", "general_action"):
            route = "conversation"

        print(f"[Router] → {route}")
        state["route"] = route
        return state
