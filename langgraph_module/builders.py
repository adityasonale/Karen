from langgraph.graph import StateGraph, END
from .state import GraphState
from .nodes import *
from .checkpoint import get_checkpointer

def build_graph(prod=False, mode='online'):
    checkpointer = get_checkpointer()
    
    builder = StateGraph(GraphState, configurable=["thread_id"])

    # Core nodes
    builder.add_node("gate_intent", intent_gate_node)

    # Subgraphs
    builder.add_node("action_handler", build_action_handler_graph(checkpointer))

    if mode == 'online':
        builder.add_node("conversation_graph", build_online_graph(checkpointer))
    else:
        builder.add_node("conversation_graph", build_api_graph(checkpointer))

    ############# Start Flow #############
    builder.set_entry_point("gate_intent")

    # Add conditional edges from router to subgraphs
    builder.add_conditional_edges(
        "gate_intent",
        lambda state:(
            "action_handler" 
            if state.get("gate_intent") == "action" 
            else "conversation_graph"
        )
    )

    builder.add_edge("action_handler", END)
    builder.add_edge("conversation_graph", END)

    ############## End Flow #############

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

def build_action_handler_graph(checkpointer):
    builder = StateGraph(GraphState)
    builder.add_node("intent_classification", intent_classifier_node)
    builder.set_entry_point("intent_classification")
    builder.set_finish_point("intent_classification")

    return builder.compile(checkpointer=checkpointer)