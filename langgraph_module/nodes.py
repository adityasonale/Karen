from .state import GraphState
from utils import preprocess_response, format_conversation_memory, get_reminder_json

from modules.function_module import create_reminder
from llm.llm_client import get_llm_response
from background_worker.tasks import extract_and_save_semantic_memory

from langchain.globals import set_debug

import yaml
from settings import SHORT_TERM_MEM

from datetime import datetime

set_debug(False)

with open("config.yaml", "r") as file:
    data = yaml.safe_load(file)
document_me = data['document_paths']['me']
vdb_me = data["document_paths"]["vdb_dir"]

class Nodes:
    def __init__(self, vstore, memory_engine, speaker, threshold, thread_worker):
        self.vector_store = vstore
        self.memory_engine = memory_engine
        self.speaker = speaker
        self.similarity_threshold = threshold
        self.thread_worker = thread_worker

    # Node 1: Similarity Search
    def similarity_search_node(self, state: GraphState) -> GraphState:

        docs = self.vector_store.similarity_search_with_score(state['query'], k=3)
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
    def llm_chain_node(self, state: GraphState) -> GraphState:

        if not state["score_info"]:
            max_score = 0
        else:
            max_score = max(score for score, _ in state["score_info"])

        print(f"[LLM Chain Node] Max Cosine Similarity: {max_score:.2f}")

        memory_parts = []

        # Short-term: recent exchanges
        if self.memory_engine.short_term_memory:
            messages = self.memory_engine.query_short_term_memory(
                k=SHORT_TERM_MEM['short_term_mem_context_size'],
            )
            short_term = "\n".join([
                f"User: {msg['user_query']}\nAssistant: {msg['assistant_response']}"
                for msg in messages
            ])
            if short_term:
                memory_parts.append(f"Recent conversation:\n{short_term}")

        # Long-term: semantically relevant past context
        long_term_results = self.memory_engine.query_long_term(state['query'], k=3)
        if long_term_results:
            long_term_texts = [
                r['metadata'].get('text', '')
                for r in long_term_results
                if r['metadata'].get('text')
            ]
            if long_term_texts:
                memory_parts.append("Relevant past context:\n" + "\n".join(long_term_texts))

        memory_content = "\n\n".join(memory_parts)

        if max_score >= self.similarity_threshold:
            print("Using content chain...")
            response = get_llm_response(
                "query-content",
                "conversation",
                state["query"],
                state["content"],
                memory_content
            )
        else:
            print("Using conversation chain...")
            response = get_llm_response(
                "query",
                "conversation",
                state["query"],
                memory_content,
            )

        state["response"] = preprocess_response(response)

        # Update short-term memory
        self.memory_engine.add_to_short_term_memory(state['query'], state['response'])

        # Persist to episodic long-term memory (foreground — fast)
        self.memory_engine.add_to_episodic_memory(state['query'], state['response'])

        # Extract and save semantic facts (background — non-blocking)
        self.thread_worker.dispatch(
            extract_and_save_semantic_memory,
            self.memory_engine,
            state['query'],
            state['response']
        )

        return state

    # Node 3: Speak Node
    def speak_node(self, state: GraphState) -> GraphState:
        self.speaker.speak(state['response'])
        return state

    def return_response_node(self, state: GraphState) -> GraphState:
        return state

    def intent_classifier_node(self, state: GraphState) -> GraphState:
        query = state["query"].lower()  # make it case-insensitive

        reminder_keywords = ["remind", "reminder"]

        if any(word in query for word in reminder_keywords):
            state["intent"] = "reminder"
        else:
            state["intent"] = "general"  # optional fallback

        return state

    def intent_gate_node(self, state: GraphState) -> GraphState:
        query = state["query"].lower()
        memory_formatted = ""
        if self.memory_engine.short_term_memory:
            # get last message from short term memory
            memory = self.memory_engine.short_term_memory[-1]
            memory_formatted = format_conversation_memory(memory['user_query'], memory['assistant_response']).lower()

        # Intent classification request
        response = get_llm_response(
            "intent",
            "gate-intent",
            query,
            memory_formatted
        )

        if response.lower().strip() == "action":
            print("No action available.")
        state["gate_intent"] = response.strip().lower()
        return state
        
    def reminder_extraction_node(self, state):
        query = state["query"]

        query_input = f"{query}\nDate today: {datetime.now().strftime('%b %d, %Y')}"

        response = (
            "query",
            "reminder-extraction",
            query_input
        )

        reminder = get_reminder_json(response)
        state['content'] = reminder

        return state
        
    def save_reminder_node(self, state):
        reminder_data = state.get("content", {})
        
        return state