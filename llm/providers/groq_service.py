from typing import Dict, Any

from llm.providers.base import BaseLLMService
from llm.providers.groq import Groq
from llm.prompts import KarenProviderPrompts


class GroqService(BaseLLMService):

    def __init__(self):
        self.model = Groq()
        self.prompts = KarenProviderPrompts(service_name="groq")

    def _handle_query(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "conversation":
            query = request.get("query", "")
            memory = request.get("memory", "")
            system, user = self.prompts.get_karen_prompt(query, memory)
            data = self.model.fetch_response(system, user)
            response = data["choices"][0]["message"]["content"] or ""

        return response

    def _handle_query_content(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "conversation":
            query = request.get("query", "")
            content = request.get("content", "")
            memory = request.get("memory", "")
            system, user = self.prompts.get_karen_content_prompt(query, memory, content)
            data = self.model.fetch_response(system, user)
            response = data["choices"][0]["message"]["content"] or ""

        return response

    def _handle_intent(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "router":
            query = request.get("query", "")
            memory = request.get("memory", "")
            system, user = self.prompts.get_router_prompt(query=query, memory=memory)
            data = self.model.fetch_response(system, user)
            response = data["choices"][0]["message"]["content"] or ""

        elif request_name == "supervisor":
            query = request.get("query", "")
            agents_formatted = request.get("memory", "")  # agents list passed via memory field
            system, user = self.prompts.get_supervisor_prompt(query=query, agents_formatted=agents_formatted)
            data = self.model.fetch_response(system, user)
            response = data["choices"][0]["message"]["content"] or ""

        return response

    def _handle_tool(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")
        response = ""

        if request_name == "reminder-extract":
            query = request.get("query", "")
            system, user = self.prompts.get_reminder_extraction_prompt(query)
            data = self.model.fetch_response(system, user)
            response = data["choices"][0]["message"]["content"] or ""

        return response

    def _handle_memory_extraction(self, request: Dict[str, Any]) -> str:
        request_name = request.get("request_name")

        if request_name == "semantic-memory-extraction":
            query = request.get("query", "")
            response = request.get("content", "")
            system, user = self.prompts.get_memory_extraction_prompt(query, response)
            data = self.model.fetch_response(system, user)
            return data["choices"][0]["message"]["content"] or "[]"

        return "[]"
