from datetime import datetime
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from llm.client import create_chat_model

from ..state import GraphState
from .base import AgentBase
from llm.prompts import addressed, with_identity
from llm.prompts._shared import karenEmailAgentSystem

from utils import sanitize_untrusted


class EmailAgent(AgentBase):
    """
    ReAct + human-in-the-loop. The approval and ask gates are AgentBase's
    (gate_node, ask_node): send_email is high risk (config.yaml: tool_policy),
    so the owner approves every send; read_emails is medium and runs directly.
    This class only sets how the approval question reads.
    """

    name = "email"
    description = "user wants to send or read email"
    tool_group = "email"
    can_ask = True
    approval_prompt = "Send it? (yes/no)"
    declined_message = "User declined to send this email. Do not send it. Ask what they'd like to change."
    approval_fields = ("to", "cc", "subject", "body")

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model(), tool_registry=container.tools)

    def build(self, checkpointer):
        return self.build_react_graph(checkpointer)

    def describe_call(self, call: dict) -> list[str]:
        if not call["name"].endswith("send_email"):
            return super().describe_call(call)
        args = call["args"]

        def _show(value, fallback):
            return sanitize_untrusted(value) if value else fallback

        return [
            "You are about to send this email:",
            f"  To:      {_show(args.get('to'), '?')}",
            f"  Cc:      {_show(args.get('cc'), '—')}",
            f"  Subject: {_show(args.get('subject'), '?')}",
            f"  Body:    {_show(args.get('body'), '?')}",
        ]

    def agent_node(self, state: GraphState) -> dict:
        if self.tools is None:
            self._bind_tools()
        if self.tools is None:
            return {"messages": addressed("Email tools are unavailable{addr}.", state.get("speaker"))}
        
        messages = state.get("messages", [])

        if not messages:
            # First entry: seed the system prompt + the initial query.
            today = datetime.now().strftime("%B %d, %Y")
            seeded = [
                SystemMessage(content=with_identity(karenEmailAgentSystem.format(today=today), state.get("speaker"))),
                HumanMessage(content=state["query"]),
            ]
            response = self._invoke_with_retry(seeded)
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
                return {"messages": [response]}
