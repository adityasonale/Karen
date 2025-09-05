from langgraph.graph import StateGraph
from .state import GraphState
from .nodes import *
from .checkpoint import get_checkpointer

def build_graph(prod: bool | None = None, mode='online'):
    
    builder = StateGraph(GraphState, configurable=["thread_id"])

    builder.add_node("similarity_search", similarity_search_node)
    builder.add_node("generate_response", llm_chain_node)
    builder.add_node("preprocess_response", preprocess_node)

    # tell langgraph where to start and where to stop
    builder.set_entry_point("similarity_search")
    builder.add_edge("similarity_search", "generate_response")
    builder.add_edge("generate_response", "preprocess_response")

    if mode == 'online':
        builder.add_node("speak_response", speak_node)
        builder.add_edge("preprocess_response", "speak_response")
        builder.set_finish_point("speak_response")
    else:
        builder.add_node("return_response", return_response_node)
        builder.add_edge("preprocess_response", "return_response")
        builder.set_finish_point("return_response")

    # compile the graph with memory backend
    checkpointer = get_checkpointer()

    return builder.compile(checkpointer=checkpointer)