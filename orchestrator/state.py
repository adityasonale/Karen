from typing import List, TypedDict, Literal, Annotated, Optional
from typing_extensions import NotRequired
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class GraphState(TypedDict, total=False):
    query: str
    response: str
    # "conversation" (no tool ran) or "complete" (an action turn): set by the
    # loop's finish node, read by store_memory.
    route: str
    thread_id: str
    speaker: dict             # who is talking: core.identity.Profile.as_state()
                              # {id, name, relationship}, set by VirtualAssistant.run
    messages: Annotated[list[BaseMessage], add_messages]

    steps: List[dict]         # this turn's action steps (memory.step),
                              # written with the turn by store_memory

    untrusted_context: bool   # True once a tool with untrusted output (web
                              # research, files, documents) ran this turn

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
