from typing import List, TypedDict, Tuple

# This tells Langgraph: “Each state will contain a list of chat messages.”
class GraphState(TypedDict, total=False):
    query: str
    context: str
    content: str
    response: str
    intent: str
    score_info: List[Tuple[float, str]]
    thread_id: str  # <-- required for checkpointing

    memory: List[Tuple[str, str]]