from langchain_core.messages import AIMessage

from ..state import GraphState
from llm.llm_service import invoke_with_tools


class AgentBase:
    """
    Shared plumbing for ReAct-style agents (ReminderAgent, MusicAgent, EmailAgent):
    the should_continue/extract_response/retry logic is identical across them —
    only agent_node's prompt-seeding differs per agent, so that stays put.
    """

    def should_continue(self, state: GraphState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "end"

    def extract_response(self, state: GraphState) -> dict:
        last_message = state["messages"][-1]
        return {"response": last_message.content}

    def _invoke_with_retry(self, messages, retries=3, delay=1):
        return invoke_with_tools(self.llm, messages, retries, delay)

    def _clean_response(self, response: AIMessage) -> str:
        return AIMessage(content=response.content, tool_calls=response.tool_calls)
