from datetime import datetime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command
from langgraph.graph import StateGraph, END

from llm.client import create_chat_model

from ..state import GraphState
from .base import AgentBase
from llm.prompts import addressed, with_identity
from llm.prompts._shared import karenEmailAgentSystem

from tools.interaction_tools import ask_user
from utils import sanitize_untrusted, has_hidden_chars


class EmailAgent(AgentBase):
    name = "email"
    description = "user wants to send or read email"

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model(), mcp_tool_registry=container.mcp_tool_registry)

    def build(self, checkpointer):
        """ReAct + human-in-the-loop: ask (clarify) and confirm (approve the send) gates."""
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.agent_node)
        builder.add_node("confirm", self.confirm_node)
        builder.add_node("tools", self.tools_node)
        builder.add_node("extract", self.extract_response)
        builder.add_node("ask", self.ask_node)

        builder.set_entry_point("agent")
        builder.add_conditional_edges(
            "agent",
            self.should_continue,
            {
                "ask": "ask",
                "tools": "confirm",  # gate before execution
                "end": "extract",
            },
        )
        # confirm and ask have no static out-edge — they return Command(goto="tools"/"agent")
        builder.add_edge("tools", "agent")
        builder.add_edge("extract", END)
        return builder.compile(checkpointer=checkpointer)

    def __init__(self, llm: BaseChatModel, mcp_tool_registry: dict):
        self.llm = llm
        self.mcp_tool_registry = mcp_tool_registry
        self.tools = None
        self._llm_with_tools = None
        self.tool_node = ToolNode([])
        self._bind_tools()

    def _bind_tools(self):
        tools = [t for t in self.mcp_tool_registry.get() if "email" in t.name.lower()]
        if tools:
            self.tools = tools
            self.llm = self.llm.bind_tools(tools + [ask_user])
            self.tool_node = ToolNode(tools)
        return tools

    def tools_node(self, state: GraphState) -> dict:
        return self.tool_node.invoke(state)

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

    def should_continue(self, state: GraphState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            if last_message.tool_calls[0]["name"] == "ask_user":
                return "ask"
            return "tools"
        return "end"

    def confirm_node(self, state: GraphState):
        """
        Human in the loop gate: pause before sending, resume on user's answer.

        This gate is the strongest control against a prompt injection reaching
        an outward action: retrieved web content now flows into this agent via
        multi-agent output chaining, and no prompt-level defence is reliable —
        so a human approves every send.
        """
        last = state["messages"][-1]
        tool_call = last.tool_calls[0]
        args = tool_call["args"]

        # Everything before interrupt() must be side-effect-free — this node
        # re-runs from the top on resume.
        def _show(value, fallback):
            return sanitize_untrusted(value) if value else fallback
        
        lines = [
            "You are about to send this email:",
            f"  To:      {_show(args.get('to'), '?')}",
            f"  Cc:      {_show(args.get('cc'), '—')}",
            f"  Subject: {_show(args.get('subject'), '?')}",
            f"  Body:    {_show(args.get('body'), '?')}",
        ]

        suspicious = [
            field for field in ("to", "cc", "subject", "body")
            if has_hidden_chars(args.get(field, ""))
        ]

        if suspicious:
            lines += ["", f"  !!  HIDDEN CHARACTERS DETECTED in: {', '.join(suspicious)}"]

        if state.get("untrusted_context"):
            lines += [
                "",
                "  !!  Content derives from web research (untrusted source) —",
                "      check the recipient and body carefully before sending.",
            ]

        lines.append("Send it? (yes/no)")

        question = "\n".join(lines)

        # Execution stops here. The graph checkpoint is saved; when the CLI
        # resumes with Command(resume=answer), this node re-runs and
        # interrupt() returns that answer instead of pausing.
        decision = interrupt({"question": question, "tool": tool_call["name"], "args": args})
        answer = str(decision).strip().lower()

        if answer in ("yes", "y", "send", "ok", "sure", "confirm"):
            return Command(goto="tools")

        # Declined: every tool_call needs a ToolMessage reply or the next
        # LLM call fails — answer them with the refusal, loop back to agent.
        declined = [
            ToolMessage(
                content="User declined to send this email. Do not send it. Ask what they'd like to change.",
                tool_call_id=tc["id"],
            )
            for tc in last.tool_calls
        ]
        return Command(goto="agent", update={"messages": declined})
    
    def ask_node(self, state: GraphState):
        """Clarifying-question gate: pause, deliver the user's answer as the tool result."""
        last = state["messages"][-1]
        tool_call = last.tool_calls[0]

        answer = interrupt({"question": tool_call["args"]["question"]})

        return Command(goto="agent", update={"messages": [
            ToolMessage(content=str(answer), tool_call_id=tool_call["id"])
        ]})