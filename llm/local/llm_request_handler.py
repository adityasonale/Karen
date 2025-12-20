from llm.local.chains import conversation_chain, conversation_with_content_chain, reminder_content_chain
from typing import Dict, Any

def handle_query_requests(request: Dict[str, Any], model) -> Dict[str, Any]:
    # result = conversation_chain.run(query)
    # return {"status": "success", "response": result, "metadata": {}}
    request_name = request.get('request_name')

    if request_name == 'conversation':

        query = request.get("query", "")
        memory = request.get("memory", "")

        chain = conversation_chain(model)

        response = chain.invoke({"query": query, "memory": memory})

    elif request_name == "reminder-extraction":
        query = request.get("query", "")

        chain = reminder_content_chain(model)
        
        response = chain.invoke({"query":query})

    return response


def handle_query_content_requests(request: Dict[str, Any], model) -> Dict[str, Any]:

    request_name = request.get('request_name')

    if request_name == 'conversation':
        query = request.get("query", "")
        content = request.get("content", "")
        memory = request.get("memory", "")

        chain = conversation_with_content_chain(model)

        response = chain.invoke({"query": query, "memory": memory, "content": content})

    return response


def handle_llm_request(request: Dict[str, Any], model) -> Dict[str, Any]:
    request_type = request.get("request_type")

    if request_type == "query":
        return handle_query_requests(request, model)
    elif request_type == "query-content":
        return handle_query_content_requests(request, model)
    else:
        return {
            "status": "error",
            "response": f"Unknown request type: '{request_type}'",
            "metadata": {}
        }