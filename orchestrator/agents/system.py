from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode

from llm.client import create_chat_model
from llm.prompts import with_identity
from llm.prompts._shared import karenSystemAgentSystem
from tools.system_tools import SYSTEM_TOOLS
from ..state import GraphState
from .base import AgentBase


class SystemAgent(AgentBase):
    """Answers time / date / battery questions with real readings — pure ReAct, no HITL."""

    name = "system"
    description = "user wants the current time, today's date, or this device's battery status"
    capability = "System — time, date, battery level"

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model())

    def build(self, checkpointer):
        return self.build_react_graph(checkpointer)

    def __init__(self, llm: BaseChatModel):
        self.tools = SYSTEM_TOOLS
        self.llm = llm.bind_tools(self.tools)
        self.tool_node = ToolNode(self.tools)

    def agent_node(self, state: GraphState) -> dict:
        messages = state.get("messages", [])

        if not messages:
            seeded = [SystemMessage(content=with_identity(karenSystemAgentSystem, state.get("speaker"))), HumanMessage(content=state["query"])]
            return {"messages": seeded + [self._invoke_with_retry(seeded)]}

        last = messages[-1]
        if isinstance(last, AIMessage) and not last.tool_calls:
            # Previous turn ended cleanly — this is a new user query
            new_human = HumanMessage(content=state["query"])
            return {"messages": [new_human, self._invoke_with_retry(messages + [new_human])]}

        # Mid ReAct loop (a ToolMessage came back) — continue
        return {"messages": [self._clean_response(self._invoke_with_retry(messages))]}
