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
        self.tools     = [create_reminder, list_reminder, update_reminder, delete_reminder]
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
            print("-------- Printing if response ---------------")
            print(seeded)
            print(response)
            print("-----------------------------------------------")
            return {"messages": seeded + [response]}
        else:
            # Follow-up turn: the user's new answer arrives in state["query"].
            # It is NOT yet in `messages`, so append it before invoking,
            # otherwise the LLM never sees the answer to its own question.
            # new_human = HumanMessage(content=state["query"])
            response = self._invoke_with_retry(messages)
            print("-------- Printing else response ---------------")
            print(response)
            print("-----------------------------------------------")
            return {"messages": [response]}
            # result = {"messages": [new_human, response]}

        # No tool call => the LLM produced a direct answer
        # (e.g. it asked for missing info, or it's done).
        # if not (isinstance(response, AIMessage) and response.tool_calls):
        #     result["response"] = response.content

        # return result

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
                if "tool_use_failed" in str(e) and attempt < retries - 1:
                    print(f"[ReminderAgent] Tool call failed, retrying ({attempt + 1}/{retries})")
                    time.sleep(delay)
                    continue
                raise

    # def finalize_node(self, state: GraphState) -> dict:
    #     """
    #     Called after tool_node completes. Reads the ToolMessage result and sets
    #     the final response without looping back through the LLM.
    #     """
    #     tool_message = next(
    #         (m for m in reversed(state["messages"]) if isinstance(m, ToolMessage)),
    #         None,
    #     )

    #     if tool_message is None:
    #         return {"response": "Your reminder has been saved."}

    #     content = tool_message.content
    #     # create_reminder returns "Failed to save reminder: ..." on error.
    #     if isinstance(content, str) and content.startswith("Failed to save reminder"):
    #         print(f"[ReminderAgent] Tool error: {content}")  # log real error
    #         return {
    #             "response": "Sorry, I couldn't save that reminder. "
    #                         "Please try again in a moment."
    #         }

    #     return {"response": content}