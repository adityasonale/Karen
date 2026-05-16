from datetime import datetime

from ..state import GraphState
from llm.llm_client import get_llm_response
from tools.reminder_tools import create_reminder
from utils import get_reminder_json


class ReminderAgent:

    def reminder_extraction_node(self, state: GraphState) -> GraphState:
        query_input = f"{state['query']}\nDate today: {datetime.now().strftime('%b %d, %Y')}"

        response = get_llm_response(
            "query",
            "reminder-extraction",
            query_input,
        )

        state["reminder"] = get_reminder_json(response)
        return state

    def save_reminder_node(self, state: GraphState) -> GraphState:
        reminder_data = state.get("reminder", {})

        if reminder_data and reminder_data.get("title"):
            result = create_reminder(
                title=reminder_data.get("title", ""),
                description=reminder_data.get("description", ""),
                due_date=reminder_data.get("date", ""),
                due_time=reminder_data.get("time", ""),
            )
            state["response"] = result
        else:
            state["response"] = "I couldn't extract the reminder details. Could you be more specific?"

        return state
