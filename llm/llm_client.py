import requests
from settings import LLM_SERVER_URL

def get_llm_response(
    request_type: str,
    request_name: str,
    query: str,
    memory: str = "",
    content: str = "",
    agents: str = ""
) -> str:
    payload = {
        "request_type": request_type,
        "request_name": request_name,
        "query": query,
        "memory": memory,
        "content": content,
        "agents": agents
    }
    response = requests.post(f"{LLM_SERVER_URL}/llm", json=payload)
    response.raise_for_status()
    return response.json()["response"]