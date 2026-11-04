from ..state import GraphState


class MemoryAgent:
    """
    The store_memory node at the end of the main graph: every exchange, from
    every route, is handed to memory here, and only here.

    What gets kept and how (short-term at once, long-term in the background,
    trivial chat skipped) is the memory layer's policy: see memory/memory.py.
    """

    def __init__(self, memory):
        self.memory = memory              # memory.Memory

    def store_node(self, state: GraphState) -> GraphState:
        self.memory.remember(
            state.get("query", ""),
            state.get("response", ""),
            route=state.get("route", "conversation"),
        )
        return state
