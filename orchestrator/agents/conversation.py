from ..state import GraphState
from llm.completions import converse
from utils import preprocess_response, wrap_untrusted
from utils.logger import get_logger

logger = get_logger(__name__)


class ConversationAgent:
    def __init__(self, retriever, memory, capabilities, similarity_threshold):
        self.retriever = retriever
        self.memory = memory              # memory.Memory
        self.capabilities = capabilities  # core.capabilities.CapabilityCatalog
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

        # Recent exchanges + relevant facts and past conversation (memory/formatting.py)
        memory_content = self.memory.recall(state["query"])

        if max_score >= self.similarity_threshold:
            logger.debug("Using content chain (score %.2f >= threshold %.2f)", max_score, self.similarity_threshold)
            # Retrieved documents are untrusted input, so they're marked as
            # data before injection.
            response = converse(
                state["query"],
                memory=memory_content,
                content=wrap_untrusted(state["content"], "documents"),
                known_systems=self.capabilities.known_systems(),
                speaker=state.get("speaker"),
            )
        else:
            logger.debug("Using conversation chain (score %.2f < threshold %.2f)", max_score, self.similarity_threshold)
            response = converse(
                state["query"],
                memory=memory_content,
                known_systems=self.capabilities.known_systems(),
                speaker=state.get("speaker"),
            )

        state["response"] = preprocess_response(response)

        return state
