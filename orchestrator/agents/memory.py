from ..state import GraphState
from background_worker.tasks import save_exchange_memory
from utils.logger import get_logger

logger = get_logger(__name__)

# Exchanges with fewer query words than this are treated as
# greetings/acknowledgements and skipped for long-term storage.
_MIN_QUERY_WORDS = 4

class MemoryAgent:
    """
    Single node at the end of the main graph that persists every exchange,
    regardless of which agent produced the response.

    Kept off the hot path: short-term memory is an in-process deque append,
    and all long-term writes (episodic embed + Qdrant, semantic LLM
    extraction) run on the ThreadWorker in the background.
    """

    def __init__(self, memory_engine, thread_worker):
        self.memory_engine = memory_engine
        self.thread_worker = thread_worker

    def store_node(self, state:GraphState) -> GraphState:
        query = state.get("query", "")
        response = state.get("response", "")

        if not response:
            return state
        
        self.memory_engine.add_to_short_term_memory(query, response)

        # Trivial-exchange guard applies only to conversation — short action
        # commands ("remind me tonight") are still worth remembering.
        route = state.get("route", "conversation")
        if route == "conversation" and len(query.split()) < _MIN_QUERY_WORDS:
            logger.debug("Skipping long-term memory for trivial exchange: %r", query)
            return state
        
        self.thread_worker.dispatch(
            save_exchange_memory,
            self.memory_engine,
            query,
            response
        )

        return state