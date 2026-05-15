from ..state import GraphState


class SupervisorAgent:

    def supervisor_node(self, state: GraphState) -> GraphState:
        route = state.get("route", "conversation")

        # Future: task decomposition across multiple agents
        # Future: handle ambiguous routes with clarification
        # Future: aggregate results from parallel agents
        # Future: error recovery and rererouting

        print(f"[Supervisor] delegating to → {route}")
        state["route"] = route
        return state
