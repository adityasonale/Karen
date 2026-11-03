from langchain_core.messages import AIMessage

from ..state import GraphState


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

    def _invoke_with_retry(self, messages):
        # Retries (connection errors, 429, 5xx — incl. llm-server's 503 when the
        # local model is busy) are handled by the client itself: see max_retries
        # in llm/client.py.
        return self.llm.invoke(messages)

    def _clean_response(self, response: AIMessage) -> str:
        return AIMessage(content=response.content, tool_calls=response.tool_calls)
