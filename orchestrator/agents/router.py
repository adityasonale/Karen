from ..state import GraphState
from llm.completions import classify_route


class RouterAgent:
    def __init__(self, memory, capabilities):
        self.memory = memory              # memory.Memory
        self.capabilities = capabilities  # core.capabilities.CapabilityCatalog

    def router_node(self, state: GraphState) -> GraphState:
        query = state["query"]
        # The last exchange only: enough to read a follow-up like "do it again"
        response = classify_route(query, self.memory.recent(1), self.capabilities.action_capabilities())

        route = response.strip().lower()
        if route not in ("conversation", "action"):
            route = "conversation"

        print(f"[Router] → {route}")
        state["route"] = route
        return state
