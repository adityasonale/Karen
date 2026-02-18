from typing import Dict, Callable, Any
from .state import GraphState
from utils import preprocess_response, format_conversation_memory, retrieve_msg_short_term, get_reminder_json

from modules.response_module import Speak
from modules.function_module import create_reminder
from memory_engine.services import MemoryEngine

# from llm.local.llm_request_handler import handle_llm_request
from llm.llm_service import LLMServices

from langchain.globals import set_debug
from langchain_community.embeddings import HuggingFaceEmbeddings

import yaml
import json
from settings import MINILM_CONFIG, LLM_SERVICE

from datetime import datetime

set_debug(False)

with open("config.yaml", "r") as file:
    data = yaml.safe_load(file)
document_me = data['document_paths']['me']
vdb_me = data["document_paths"]["vdb_dir"]


vector_store: Any = None
embedding_model = None
memory_engine = MemoryEngine(embedding_dim=MINILM_CONFIG['embedding_dim'], data_dir='data')
similarity_threshold: float = 0.75  # default, can override
llm_service = LLMServices()

# Optional: provide initialization method for injecting dependencies
def initialize_nodes(vstore: Any, threshold: float, embed_model=None):
    global vector_store, similarity_threshold, embedding_model, mem_vdb
    vector_store = vstore
    # intent_model = intent_fn
    similarity_threshold = threshold

    if embedding_model:
        embedding_model = embed_model
    else:
        embedding_model = HuggingFaceEmbeddings(
            model_name=MINILM_CONFIG["model_path"]
            encode_kwargs={"batch_size": 32}
        )

# Node 1: Similarity Search
def similarity_search_node(state: GraphState) -> GraphState:

    docs = vector_store.similarity_search_with_score(state['query'], k=3)
    context = "\n\n".join([doc.page_content for doc, _ in docs])

    score_info = [(float(1 - cosine_distance), doc.page_content) for doc, cosine_distance in docs]
    content = ""

    for cosine_similarity, text in score_info:
        # print(f"Cosine Similarity: {sim:.2f}")
        # print(text)
        if cosine_similarity > data['similarity_threshold']:
            content += f"\n\n{text}"

    state["context"] = context
    state["content"] = content
    state["score_info"] = score_info
    return state

# Node 2: Run LLM Chain
def llm_chain_node(state: GraphState) -> GraphState:

    if not state["score_info"]:
        max_score = 0
    else:
        max_score = max(score for score, _ in state["score_info"])

    print(f"[LLM Chain Node] Max Cosine Similarity: {max_score:.2f}")

    memory_content = ""
    if memory_engine.retrieval.short_term_memory:
        # Get embedding for the user input with HuggingFace embeddings)
        query_embedding = embedding_model.embed_query(state["query"])
        if LLM_SERVICE == 'local':
            # messages = retrieve_msg_short_term(short_term_memory, query_embedding, 1)
            messages = memory_engine.retrieve_short_term_memory(query_embedding, 1)
            memory_content = "\n".join([
                f"User: {msg['user_query']}\nAssistant: {msg['assistant_response']}"
                for msg in messages
            ])
        else:
            all_text = []
            for memory in memory_engine.retrieval.short_term_memory:
                all_text.append(memory["user_query"])
                all_text.append(memory["assistant_response"])  # was duplicating user_query
            memory_content = "\n".join(all_text)

    if max_score >= similarity_threshold:
        print("Using content chain...")

        llm_request = {
            "request_type": "query-content",
            "request_name": "conversation",
            "query" : state["query"],
            "content" : state["content"],
            "memory" : memory_content
        }

        response = llm_service.get_llm_response(llm_request)

    else:
        print("Using coversation chain...")

        llm_request = {
            "request_type": "query",
            "request_name": "conversation",
            "query" : state["query"],
            "memory" : memory_content
        }

        response = llm_service.get_llm_response(llm_request)
        
    state["response"] = preprocess_response(response)

    formatted_response = format_conversation_memory(state['query'], state['response'])
    formatted_response_embedding = embedding_model.embed_query(formatted_response)
    memory_engine.add_to_short_term_memory(state['query'], state['response'], formatted_response_embedding)

    return state

# Node 3: Speak Node
def speak_node(state: GraphState) -> GraphState:
    Speak(state['response'])
    return state

def return_response_node(state: GraphState) -> GraphState:
    return state

def intent_classifier_node(state: GraphState) -> GraphState:
    query = state["query"].lower()  # make it case-insensitive

    reminder_keywords = ["remind", "reminder"]

    if any(word in query for word in reminder_keywords):
        state["intent"] = "reminder"
    else:
        state["intent"] = "general"  # optional fallback

    return state

def intent_gate_node(state: GraphState) -> GraphState:
    query = state["query"].lower()
    memory_formatted = ""
    if memory_engine.retrieval.short_term_memory:
        # get last message from short term memory
        memory = memory_engine.retrieval.short_term_memory[-1]
        memory_formatted = format_conversation_memory(memory['user_query'], memory['assistant_response']).lower()

    # Intent classification request
    llm_request = {
        "request_type": "intent",
        "request_name": "gate-intent",
        "query": query,
        "memory": memory_formatted
    }

    response = llm_service.get_llm_response(llm_request)
    if response.lower().strip() == "action":
        print("No action available.")
    state["gate_intent"] = response.strip().lower()
    return state
    
def reminder_extraction_node(state):
    query = state["query"]

    query_input = f"{query}\nDate today: {datetime.now().strftime('%b %d, %Y')}"

    llm_request = {
        "request_type": "query",
        "request_name": "reminder-extraction",
        "query": query_input
    }

    response = llm_service.get_llm_response(llm_request)
    reminder = get_reminder_json(response)
    state['content'] = reminder

    return state
    
def save_reminder_node(state):
    reminder_data = state.get("content", {})
    
    return state