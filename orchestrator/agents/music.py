from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode

from ..state import GraphState
from .base import AgentBase
from llm.prompts._shared import karenMusicAgentSystem


class MusicAgent(AgentBase):
    def __init__(self, llm: BaseChatModel, tools: list):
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
            return {"messages": seeded + [self._clean_response(response)]}
        else:
            last = messages[-1]
            if isinstance(last, AIMessage) and not last.tool_calls:
                new_human = HumanMessage(content=state["query"])
                response = self._invoke_with_retry(messages + [new_human])
                return {"messages": messages + [new_human, self._clean_response(response)]}
            else:
                response = self._invoke_with_retry(messages)
                return {"messages": [self._clean_response(response)]}
