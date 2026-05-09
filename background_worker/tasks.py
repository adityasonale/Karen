import json
from llm.llm_client import get_llm_response

def extract_and_save_semantic_memory(memory_engine, query, response):
    try:
        raw = get_llm_response(
            request_type="memory-extraction",
            request_name="semantic-memory-extraction",
            query=query,
            content=response
        )

        facts = json.loads(raw)
        if facts:
            memory_engine.add_to_semantic_memory(facts)
    except Exception as e:
        print(f"[SemanticMemory] Extraction failed: {e}")