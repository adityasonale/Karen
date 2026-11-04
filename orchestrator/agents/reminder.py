from datetime import datetime
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from llm.client import create_chat_model

from ..state import GraphState
from .base import AgentBase
from llm.prompts import with_identity
from llm.prompts._shared import karenReminderAgentSystem


class ReminderAgent(AgentBase):
    name = "reminder"
    description = "user wants to set a reminder or schedule something"
    capability = "Reminders — create, list, update, delete scheduled reminders"
    tool_group = "reminders"

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model(), tool_registry=container.tools)

    def build(self, checkpointer):
        return self.build_react_graph(checkpointer)

    def agent_node(self, state: GraphState) -> dict:
        messages = state.get("messages", [])

        if not messages:
            # First entry: seed the system prompt + the initial query.
            today = datetime.now().strftime("%B %d, %Y")
            seeded = [
                SystemMessage(content=with_identity(karenReminderAgentSystem.format(today=today), state.get("speaker"))),
                HumanMessage(content=state["query"]),
            ]
            response = self._invoke_with_retry(seeded)
            # Persist seed + response into state via add_messages.
            return {"messages": seeded + [response]}
        else:
            last = messages[-1]
            if isinstance(last, AIMessage) and not last.tool_calls:
                # Previous turn ended cleanly — new user query, append it
                new_human = HumanMessage(content=state["query"])
                response = self._invoke_with_retry(messages + [new_human])
                return {"messages": [new_human, response]}
            else:
                # Mid ReAct loop — ToolMessage or AIMessage with tool_calls
                # don't append query, just continue the loop
                response = self._invoke_with_retry(messages)
                return {"messages": [self._clean_response(response)]}
