from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode

from ..state import GraphState
from .base import AgentBase
from llm.prompts._shared import karenMusicAgentSystem
from settings import _MUSIC_TOOL_NAMES


class MusicAgent(AgentBase):
    def __init__(self, llm: BaseChatModel, mcp_tool_registry):
        self.llm = llm
        self.mcp_tool_registry = mcp_tool_registry
        self.tools = None
        self.tool_node = ToolNode([])
        self._bind_tools()

    def _bind_tools(self):
        tools = [t for t in self.mcp_tool_registry.get() if t.name in _MUSIC_TOOL_NAMES]
        if tools:
            self.tools = tools
            self.llm = self.llm.bind_tools(tools)
            self.tool_node = ToolNode(self.tools or [])

    def tools_node(self, state: GraphState) -> dict:
        return self.tool_node.invoke(state)

    def agent_node(self, state: GraphState) -> dict:
        if self.tools is None:
            self._bind_tools()
        if self.tools is None:
            return {"messages": "Music tools are unavailable, Boss."}
        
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
