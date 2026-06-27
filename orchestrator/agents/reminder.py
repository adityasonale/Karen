from datetime import datetime
import time
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from ..state import GraphState
from tools.reminder_tools import create_reminder, list_reminder, update_reminder, delete_reminder
from llm.prompts._shared import karenReminderAgentSystem


class ReminderAgent:

    def __init__(self, llm: BaseChatModel):
        self.tools = [create_reminder, list_reminder, update_reminder, delete_reminder]
        self.llm = llm.bind_tools(self.tools)
        self.tool_node = ToolNode(self.tools)

    def agent_node(self, state: GraphState) -> dict:
        messages = state.get("messages", [])

        if not messages:
            # First entry: seed the system prompt + the initial query.
            today = datetime.now().strftime("%B %d, %Y")
            seeded = [
                SystemMessage(content=karenReminderAgentSystem.format(today=today)),
                HumanMessage(content=state["query"]),
            ]
            response = self._invoke_with_retry(seeded)
            # Persist seed + response into state via add_messages.
            # result = {"messages": seeded + [response]}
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
                print(f"[ReminderAgent] Exception caught: {str(e)[:100]}")  # ← add this
                error_str = str(e)
                is_retryable = (
                    "tool_use_failed" in error_str or
                    "503"             in error_str or
                    "over capacity"   in error_str
                )
                if is_retryable and attempt < retries - 1:
                    wait = delay * (2 ** attempt)
                    print(f"[ReminderAgent] Retrying ({attempt + 1}/{retries}) in {wait}s")
                    time.sleep(wait)
                    continue
                raise