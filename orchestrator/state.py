from typing import List, TypedDict, Tuple, Literal, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class GraphState(TypedDict, total=False):
    query: str
    context: str
    content: str
    response: str
    route: Literal["conversation", "action", "reminder", "general_action"]
    score_info: List[Tuple[float, str]]
    thread_id: str
    memory: List[Tuple[str, str]]
    reminder: dict
    messages: Annotated[list[BaseMessage], add_messages]
