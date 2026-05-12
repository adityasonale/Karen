from typing import Dict, Any

from llm.providers.base import BaseLLMService
from llm.local.chains import (
    conversation_chain,
    conversation_with_content_chain,
    reminder_content_chain,
    intent_gate_chain,
)


class LocalService(BaseLLMService):

    def __init__(self, model):
        self.model = model

    def _handle_query(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "conversation":
            query = request.get("query", "")
            memory = request.get("memory", "")
            chain = conversation_chain(self.model)
            response = chain.invoke({"query": query, "memory": memory})

        elif request_name == "reminder-extraction":
            query = request.get("query", "")
            chain = reminder_content_chain(self.model)
            response = chain.invoke({"query": query})

        return response

    def _handle_query_content(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "conversation":
            query = request.get("query", "")
            content = request.get("content", "")
            memory = request.get("memory", "")
            chain = conversation_with_content_chain(self.model)
            response = chain.invoke({"query": query, "memory": memory, "content": content})

        return response

    def _handle_intent(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "gate-intent":
            query = request.get("query", "")
            memory = request.get("memory", "")
            chain = intent_gate_chain(self.model)
            response = chain.invoke({"query": query, "memory": memory})

        return response

    def _handle_memory_extraction(self, request: Dict[str, Any]) -> str:
        # Not implemented for local model
        return "[]"
