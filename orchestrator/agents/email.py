from datetime import datetime
import time
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command

from ..state import GraphState
from llm.prompts._shared import karenEmailAgentSystem

from tools.interaction_tools import ask_user


class EmailAgent:

    def __init__(self, llm: BaseChatModel, tools: list):
        self.tools = tools
        self.llm = llm.bind_tools(self.tools + [ask_user])
        self.tool_node = ToolNode(self.tools)

    def agent_node(self, state: GraphState) -> dict:
        messages = state.get("messages", [])

        if not messages:
            # First entry: seed the system prompt + the initial query.
            today = datetime.now().strftime("%B %d, %Y")
            seeded = [
                SystemMessage(content=karenEmailAgentSystem.format(today=today)),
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
                    print(f"[EmailAgent] Retrying ({attempt + 1}/{retries}) in {wait}s")
                    time.sleep(wait)
                    continue
                raise

    def confirm_node(self, state: GraphState):
        """Human in the loop gate: pause before sending, resume on user's answer."""
        last = state["messages"][-1]
        tool_call = last.tool_calls[0]
        args = tool_call["args"]

        question = (
            "You are about to send this email:\n"
            f"  To:      {args.get('to', '?')}\n"
            f"  Cc:      {args.get('cc', '') or '—'}\n"
            f"  Subject: {args.get('subject', '?')}\n"
            f"  Body:    {args.get('body', '?')}\n"
            "Send it? (yes/no)"
        )

        # Execution stops here. The graph checkpoint is saved; when the CLI
        # resumes with Command(resume=answer), this node re-runs and
        # interrupt() returns that answer instead of pausing.
        decision = interrupt({"question": question, "tool": tool_call["name"], "args": args})

        if str(decision).strip().lower() in ("yes", "y", "send", "ok", "sure", "confirm"):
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