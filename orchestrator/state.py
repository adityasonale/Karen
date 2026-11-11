from typing import List, TypedDict, Tuple, Literal, Annotated, Optional
from typing_extensions import NotRequired
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class GraphState(TypedDict, total=False):
    query: str
    context: str
    content: str
    response: str
    # "conversation" | "action" (router) | an action agent's route name (see
    # agents/registry.py) | "complete". A plain str, since agent routes come
    # from the registry rather than a hand-kept Literal.
    route: str
    score_info: List[Tuple[float, str]]
    thread_id: str
    speaker: dict             # who is talking: core.identity.Profile.as_state()
                              # {id, name, relationship}, set by VirtualAssistant.run
    memory: List[Tuple[str, str]]
    reminder: dict
    messages: Annotated[list[BaseMessage], add_messages]
    
    plan: List[dict]          # remaining steps: [{"agent": str, "task": str}, ...]
    agent_results: List[str]
    loop_count: int
    original_query: str       # the full user request, preserved while per-agent
                              # sub-tasks temporarily overwrite `query` during the loop
    step_task: str            # the current step's task as planned, before earlier
                              # output is prepended; the turn log records it
    steps: List[dict]         # this turn's finished action steps (memory.step),
                              # written with the turn by store_memory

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
