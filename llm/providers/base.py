from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseLLMService(ABC):

    def handle_request(self, request: Dict[str, Any]) -> str:
        """Route request to the appropriate handler."""
        request_type = request.get("request_type")

        if request_type == "query":
            return self._handle_query(request)
        elif request_type == "query-content":
            return self._handle_query_content(request)
        elif request_type == "intent":
            return self._handle_intent(request)
        elif request_type == "memory-extraction":
            return self._handle_memory_extraction(request)
        elif request_type == "tool":
            return self._handle_tool(request)
        else:
            raise ValueError(f"Unknown request type: '{request_type}'")

    @abstractmethod
    def _handle_query(self, request: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def _handle_query_content(self, request: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def _handle_intent(self, request: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def _handle_memory_extraction(self, request: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def _handle_tool(self, request: Dict[str, Any]) -> str:
        pass
