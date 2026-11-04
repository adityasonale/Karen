from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from ..state import GraphState
from .base import AgentBase
from llm.prompts import addressed, with_identity
from llm.prompts._shared import karenMusicAgentSystem
from llm.client import create_chat_model


class MusicAgent(AgentBase):
    name = "music"
    description = "user wants to play, pause, skip, queue, or ask about music / Spotify"

    # Its tools are the "music" group of the tool registry (config.yaml: tool_policy).
    tool_group = "music"

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model(), tool_registry=container.tools)

    def build(self, checkpointer):
        return self.build_react_graph(checkpointer)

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
