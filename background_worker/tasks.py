from .worker import celery

@celery.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5
)
def summarize_and_store(self, turns, session_id, source):
    try:
        # Step 1: Summarize turns via LLM
        # Step 2: Embed summary
        # Step 3: Store in ChromaDB
        pass
    except Exception as exc:
        raise self.retry(exc=exc)

@celery.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5
)
def store_to_long_term(self, summary, session_id, source):
    try:
        # Store in ChromaDB
        pass
    except Exception as exc:
        raise self.retry(exc=exc)