from typing import List, TypedDict, Tuple, Literal, Annotated, Optional
from typing_extensions import NotRequired
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class GraphState(TypedDict, total=False):
    query: str
    context: str
    content: str
    response: str
    route: Literal["conversation", "action", "reminder", "research", "general_action", "mcp_status", "email", "music", "code", "complete"]
    score_info: List[Tuple[float, str]]
    thread_id: str
    memory: List[Tuple[str, str]]
    reminder: dict
    messages: Annotated[list[BaseMessage], add_messages]
    
    plan: List[dict]          # remaining steps: [{"agent": str, "task": str}, ...]
    agent_results: List[str]
    loop_count: int
    original_query: str       # the full user request, preserved while per-agent
                              # sub-tasks temporarily overwrite `query` during the loop

    untrusted_context: bool   # True if any agent result so far came from an
                              # untrusted source (e.g. web research)

class ResearchAgentState(TypedDict):
    # ---- Required at initialisation ----
    query:          str
    iteration:      int
    max_iterations: int
    answer: str
    plan_index: int

    # ---- Populated during run ----
    research_plan:  NotRequired[Optional[list[str]]]
    search_query:   NotRequired[Optional[str]]
    decision:       NotRequired[str]
    notes:          NotRequired[list[dict]] ## list of {question, search_query, results}
