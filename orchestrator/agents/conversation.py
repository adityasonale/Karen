from ..state import GraphState
from llm.llm_client import get_llm_response
from background_worker.tasks import extract_and_save_semantic_memory
from utils import preprocess_response
from settings import SHORT_TERM_MEM
from utils.logger import get_logger

logger = get_logger(__name__)


class ConversationAgent:
    def __init__(self, vector_store, memory_engine, speaker, similarity_threshold, thread_worker):
        self.vector_store = vector_store
        self.memory_engine = memory_engine
        self.speaker = speaker
        self.similarity_threshold = similarity_threshold
        self.thread_worker = thread_worker

    def similarity_search_node(self, state: GraphState) -> GraphState:
        docs = self.vector_store.similarity_search_with_score(state['query'], k=3)
        context = "\n\n".join([doc.page_content for doc, _ in docs])
        score_info = [(float(1 - cosine_distance), doc.page_content) for doc, cosine_distance in docs]

        content = ""
        for cosine_similarity, text in score_info:
            if cosine_similarity > self.similarity_threshold:
                content += f"\n\n{text}"

        state["context"] = context
        state["content"] = content
        state["score_info"] = score_info
        return state

    def llm_chain_node(self, state: GraphState) -> GraphState:
        max_score = max((s for s, _ in state["score_info"]), default=0)
        logger.debug("Max cosine similarity: %.2f (search_query='%s')", max_score, state.get("search_query", state["query"]))

        memory_parts = []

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
            logger.debug("Using content chain (score %.2f >= threshold %.2f)", max_score, self.similarity_threshold)
            response = get_llm_response(
                "query-content",
                "conversation",
                state["query"],
                state["content"],
                memory_content,
            )
        else:
            logger.debug("Using conversation chain (score %.2f < threshold %.2f)", max_score, self.similarity_threshold)
            response = get_llm_response(
                "query",
                "conversation",
                state["query"],
                memory_content,
            )

        state["response"] = preprocess_response(response)

        self.memory_engine.add_to_short_term_memory(state['query'], state['response'])
        self.memory_engine.add_to_episodic_memory(state['query'], state['response'])

        self.thread_worker.dispatch(
            extract_and_save_semantic_memory,
            self.memory_engine,
            state['query'],
            state['response'],
        )

        return state

    def speak_node(self, state: GraphState) -> GraphState:
        self.speaker.speak(state['response'])
        return state

    def return_response_node(self, state: GraphState) -> GraphState:
        return state
