import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph .prebuilt import ToolNode

from ..state import GraphState
from llm.prompts._shared import karenMusicAgentSystem


class MusicAgent:
    def __init__(self, llm:BaseChatModel, tools:list):
        self.tools = tools
        self.llm = llm.bind_tools(tools)
        self.tool_node = ToolNode(self.tools)

    def agent_node(self, state: GraphState) -> dict:
        messages = state.get("messages", [])

        if not messages:
            seeded = [
                SystemMessage(content=karenMusicAgentSystem),
                HumanMessage(content=state["query"]),
            ]
            response = self._invoke_with_retry(seeded)
            return {"messages": seeded + [response]}
        else:
            last = messages[-1]
            if isinstance(last, AIMessage) and not last.tool_calls:
                new_human = HumanMessage(content=state["query"])
                response = self._invoke_with_retry(messages + [new_human])
                return {"messages": [new_human, response]}
            else:
                response = self._invoke_with_retry(messages)
                return {"messages": [response]}
            
    def should_continue(self, state: GraphState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "end"
    
    def extract_response(self, state: GraphState) -> dict:
        last_message = state["messages"][-1]
        return {"response": last_message.content}

    def _invoke_with_retry(self, messages, retries=3, delay=1):
        for attempt in range(retries):
            try:
                return self.llm.invoke(messages)
            except Exception as e:
                error_str = str(e)
                is_retryable = (
                    "tool_use_failed" in error_str or
                    "503"             in error_str or
                    "over capacity"   in error_str
                )
                if is_retryable and attempt < retries - 1:
                    wait = delay * (2 ** attempt)
                    print(f"[MusicAgent] Retrying ({attempt + 1}/{retries}) in {wait}s")
                    time.sleep(wait)
                    continue
                raise