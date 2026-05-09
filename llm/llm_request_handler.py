from llm.local.chains import conversation_chain, conversation_with_content_chain, reminder_content_chain, intent_gate_chain
from llm.prompts import KarenProviderPrompts
from typing import Dict, Any
from settings import LLM_SERVICE

def handle_query_requests(request: Dict[str, Any], model) -> Dict[str, Any]:
    # result = conversation_chain.run(query)
    # return {"status": "success", "response": result, "metadata": {}}
    request_name = request.get('request_name')
    response = ""

    if request_name == 'conversation':
        query = request.get("query", "")
        memory = request.get("memory", "")

        if LLM_SERVICE == "local":
            chain = conversation_chain(model)
            response = chain.invoke({"query": query, "memory": memory})
        
        elif LLM_SERVICE == "groq":
            karen_prompt = KarenProviderPrompts(service_name=LLM_SERVICE)
            system, user = karen_prompt.get_karen_prompt(query, memory)
            data = model.fetch_response(system, user)
            response = data['choices'][0]['message']['content'] or ''


    elif request_name == "reminder-extraction":
        if LLM_SERVICE == "local":
            query = request.get("query", "")
            chain = reminder_content_chain(model)
            response = chain.invoke({"query":query})

    return response


def handle_query_content_requests(request: Dict[str, Any], model) -> Dict[str, Any]:

    request_name = request.get('request_name')
    response = ""

    query = request.get("query", "")
    content = request.get("content", "")
    memory = request.get("memory", "")

    if request_name == 'conversation':
        if LLM_SERVICE == 'local':
            chain = conversation_with_content_chain(model)
            response = chain.invoke({"query": query, "memory": memory, "content": content})

        elif LLM_SERVICE == 'groq':
            karen_prompt = KarenProviderPrompts(service_name=LLM_SERVICE)
            system, user = karen_prompt.get_karen_content_prompt(query, memory, content)
            data = model.fetch_response(system, user)
            response = data['choices'][0]['message']['content'] or ''

    return response

def handle_intent_request(request: Dict[str, Any], model) -> Dict[str, Any]:
    request_name = request.get('request_name')
    response = ""
    query = request.get("query", "")
    memory = request.get("memory", "")

    if request_name == 'gate-intent':
        if LLM_SERVICE == 'local':
            chain = intent_gate_chain(model)
            response = chain.invoke({"query": query, "memory":memory})
        
        elif LLM_SERVICE == 'groq':
            karen_prompt = KarenProviderPrompts(service_name=LLM_SERVICE)
            system, user = karen_prompt.get_karen_intent_gate_prompt(query=query, memory=memory)
            data = model.fetch_response(system, user)
            response = data['choices'][0]['message']['content'] or ''

    return response

def handle_memory_request(request, model):
    request_name = request.get('request_name')

    if request_name == 'semantic-memory-extraction':
        query = request.get('query', '')
        response = request.get('content', '')

        if LLM_SERVICE == 'groq':
            karen_prompt = KarenProviderPrompts(service_name=LLM_SERVICE)
            system, user = karen_prompt.get_memory_extraction_prompt(query, response)
            data = model.fetch_response(system, user)
            return data['choices'][0]['message']['content'] or '[]'

    return '[]'


def handle_llm_request(request: Dict[str, Any], model) -> Dict[str, Any]:
    request_type = request.get("request_type")

    if request_type == "query":
        return handle_query_requests(request, model)
    elif request_type == "query-content":
        return handle_query_content_requests(request, model)
    elif request_type == 'intent':
        return handle_intent_request(request, model)
    elif request_type == 'memory-extraction':
        return handle_memory_request(request, model)
    else:
        return {
            "status": "error",
            "response": f"Unknown request type: '{request_type}'",
            "metadata": {}
        }