from ..state import GraphState


class MemoryAgent:
    """
    The store_memory node at the end of the main graph: every exchange, from
    every route, is handed to memory here, and only here.

    What gets kept and how (short-term at once, the turn log in the
    background) is the memory layer's policy: see memory/memory.py.
    """

    def __init__(self, memory):
        self.memory = memory              # memory.Memory

    def store_node(self, state: GraphState) -> GraphState:
        route = state.get("route", "conversation")
        self.memory.remember(
            state.get("query", ""),
            state.get("response", ""),
            route=route,
            # Steps belong to an action turn; on a conversation turn the
            # checkpointed thread may still hold the previous action's.
            steps=state.get("steps", []) if route == "complete" else [],
            speaker_id=(state.get("speaker") or {}).get("id"),
            thread_id=state.get("thread_id"),
        )
        return state
