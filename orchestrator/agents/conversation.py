from ..state import GraphState
from llm.llm_client import get_llm_response
from utils import preprocess_response, wrap_untrusted
from settings import SHORT_TERM_MEM
from utils.logger import get_logger

logger = get_logger(__name__)


class ConversationAgent:
    def __init__(self, retriever, memory_engine, speaker, similarity_threshold):
        self.retriever = retriever
        self.memory_engine = memory_engine
        self.speaker = speaker
        self.similarity_threshold = similarity_threshold

    def similarity_search_node(self, state: GraphState) -> GraphState:
        hybrid_docs, score_info = self.retriever.search(state["query"])

        max_score = max((s for s, _ in score_info), default=0)
        context = "\n\n".join([doc.page_content for doc in hybrid_docs])
        content = context if max_score >= self.similarity_threshold else ""

        state["context"] = context
        state["content"] = content
        state["score_info"] = score_info
        return state

    def llm_chain_node(self, state: GraphState) -> GraphState:
        max_score = max((s for s, _ in state["score_info"]), default=0)
        logger.debug("Max cosine similarity: %.2f", max_score)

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

        long_term_results = self.memory_engine.query_long_term(state['query'])
        if long_term_results:
            # Semantic (durable facts) and episodic (past exchanges) are labelled
            # distinctly so the LLM can tell "what's true about the user" from
            # "what was said once". Content lives under different metadata keys.
            facts = [
                r['metadata']['fact']
                for r in long_term_results
                if r.get('source') == 'semantic' and r['metadata'].get('fact')
            ]
            past = [
                r['metadata']['text']
                for r in long_term_results
                if r.get('source') == 'episodic' and r['metadata'].get('text')
            ]
            if facts:
                memory_parts.append("Known facts about the user:\n" + "\n".join(facts))
            if past:
                memory_parts.append("Relevant past conversation:\n" + "\n".join(past))

        memory_content = "\n\n".join(memory_parts)

        if max_score >= self.similarity_threshold:
            logger.debug("Using content chain (score %.2f >= threshold %.2f)", max_score, self.similarity_threshold)
            # Signature is (request_type, request_name, query, memory, content).
            # These were previously passed swapped — RAG content landed in {memory}
            # and conversation memory in {content}, while the prompt tells the model
            # to treat <content> as the primary reference. Retrieved documents are
            # also untrusted input, so they're marked as data before injection.
            response = get_llm_response(
                "query-content",
                "conversation",
                state["query"],
                memory=memory_content,
                content=wrap_untrusted(state["content"], "documents"),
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

        return state

    def speak_node(self, state: GraphState) -> GraphState:
        self.speaker.speak(state['response'])
        return state

    def return_response_node(self, state: GraphState) -> GraphState:
        return state
