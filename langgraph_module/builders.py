from langgraph.graph import StateGraph, END
from .state import GraphState
from .nodes import *
from .checkpoint import get_checkpointer

def build_graph(prod=False, mode='online'):
    checkpointer = get_checkpointer()
    
    builder = StateGraph(GraphState, configurable=["thread_id"])

    # Core nodes
    builder.add_node("intent_classification", intent_classifier_node)

    # Subgraphs
    builder.add_node("reminder_graph", build_reminder_graph(checkpointer))
    if mode == 'online':
        builder.add_node("conversation_graph", build_online_graph(checkpointer))
    else:
        builder.add_node("conversation_graph", build_api_graph(checkpointer))

    # Flow
    builder.set_entry_point("intent_classification")

    # Add conditional edges from router to subgraphs
    builder.add_conditional_edges(
        "intent_classification",
        lambda state: "reminder_graph" if state.get("intent") == "reminder" else "conversation_graph"
    )

    builder.add_edge("reminder_graph", END)
    builder.add_edge("conversation_graph", END)

    return builder.compile(checkpointer=checkpointer)


def build_base_graph():
    builder = StateGraph(GraphState, configurable=["thread_id"])
    builder.add_node("similarity_search", similarity_search_node)
    builder.add_node("generate_response", llm_chain_node)
    builder.set_entry_point("similarity_search")
    builder.add_edge("similarity_search", "generate_response")
    
    return builder


def build_online_graph(checkpointer):
    builder = build_base_graph()
    builder.add_node("speak_response", speak_node)
    builder.add_edge("generate_response", "speak_response")
    builder.set_finish_point("speak_response")

    return builder.compile(checkpointer=checkpointer)


def build_api_graph(checkpointer):
    builder = build_base_graph()
    builder.add_node("return_response", return_response_node)
    builder.add_edge("generate_response", "return_response")
    builder.set_finish_point("return_response")

    return builder.compile(checkpointer=checkpointer)


def build_reminder_graph(checkpointer):
    builder = StateGraph(GraphState)
    builder.add_node("extract_reminder", reminder_extraction_node)
    builder.add_node("save_reminder", save_reminder_node)
    builder.set_entry_point("extract_reminder")
    builder.add_edge("extract_reminder", "save_reminder")
    builder.set_finish_point("save_reminder")

    return builder.compile(checkpointer=checkpointer)
