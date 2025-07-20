from typing import Dict, Callable, Any
from .state import GraphState
from utils import preprocess_response
from modules.response_module import Speak

import yaml

with open("config.yaml", "r") as file:
    data = yaml.safe_load(file)
document_me = data['document_paths']['me']
vdb_me = data["document_paths"]["vdb_dir"]

# Global objects to be injected from outside
llm_chains: dict[str, Any] = {}
vector_store: Any = None
# intent_model: Callable[[str], str] = None
similarity_threshold: float = 0.75  # default, can override

# Optional: provide initialization method for injecting dependencies
def initialize_nodes(chains: dict[str, Any], vstore: Any, threshold: float):
    global llm_chains, vector_store, similarity_threshold
    llm_chains = chains
    vector_store = vstore
    # intent_model = intent_fn
    similarity_threshold = threshold

# Node 1: Similarity Search
def similarity_search_node(state: GraphState) -> GraphState:

    docs = vector_store.similarity_search_with_score(state['query'], k=3)
    context = "\n\n".join([doc.page_content for doc, _ in docs])

    score_info = [(1 - cosine_distance, doc.page_content) for doc, cosine_distance in docs]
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
    
    if max_score >= similarity_threshold:
        print("Using content chain...")
        result = llm_chains["content_chain"].invoke({"query": state["query"], "content": state["content"]})
    else:
        print("Using coversation chain...")
        result = llm_chains['conversation_chain'].invoke({"query": state["query"]})
    state["response"] = result
    return state

# Node 3: Preprocess
def preprocess_node(state: GraphState) -> GraphState:
    state["response"] = preprocess_response(state["response"])
    return  state

# Node 4: Speak Node
def speak_node(state: GraphState) -> GraphState:
    Speak(state['response'])
    return state