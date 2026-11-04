from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode

from ..state import GraphState
from .base import AgentBase
from llm.prompts import addressed, with_identity
from llm.prompts._shared import karenMusicAgentSystem
from llm.client import create_chat_model


class MusicAgent(AgentBase):
    name = "music"
    description = "user wants to play, pause, skip, queue, or ask about music / Spotify"

    # Explicit allowlist of Veronica's Spotify tools (no shared prefix to match on).
    TOOL_NAMES = {
        "veronica__search_track",
        "veronica__play",
        "veronica__pause",
        "veronica__next_track",
        "veronica__add_to_queue",
        "veronica__now_playing",
    }

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model(), mcp_tool_registry=container.mcp_tool_registry)

    def build(self, checkpointer):
        return self.build_react_graph(checkpointer, tools_node=self.tools_node)

    def __init__(self, llm: BaseChatModel, mcp_tool_registry):
        self.llm = llm
        self.mcp_tool_registry = mcp_tool_registry
        self.tools = None
        self.tool_node = ToolNode([])
        self._bind_tools()

    def _bind_tools(self):
        tools = [t for t in self.mcp_tool_registry.get() if t.name in self.TOOL_NAMES]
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
            return {"messages": addressed("Music tools are unavailable{addr}.", state.get("speaker"))}
        
        messages = state.get("messages", [])

        if not messages:
            seeded = [
                SystemMessage(content=with_identity(karenMusicAgentSystem, state.get("speaker"))),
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
