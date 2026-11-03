from ..state import GraphState
from llm.completions import classify_route
from utils import format_conversation_memory


class RouterAgent:
    def __init__(self, memory_engine, capabilities):
        self.memory_engine = memory_engine
        self.capabilities = capabilities  # core.capabilities.CapabilityCatalog

    def router_node(self, state: GraphState) -> GraphState:
        query = state["query"]
        memory_formatted = ""

        if self.memory_engine.short_term_memory:
            last = self.memory_engine.short_term_memory[-1]
            memory_formatted = format_conversation_memory(
                last['user_query'], last['assistant_response']
            )

        response = classify_route(query, memory_formatted, self.capabilities.action_capabilities())

        route = response.strip().lower()
        if route not in ("conversation", "action"):
            route = "conversation"

        print(f"[Router] → {route}")
        state["route"] = route
        return state
