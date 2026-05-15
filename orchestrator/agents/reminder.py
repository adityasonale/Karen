from datetime import datetime

from ..state import GraphState
from llm.llm_client import get_llm_response
from modules.function_module import create_reminder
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
            create_reminder(
                title=reminder_data.get("title", ""),
                description=reminder_data.get("description", ""),
                due_date=reminder_data.get("date", ""),
            )
            state["response"] = f"Reminder set: {reminder_data.get('title')}"
        else:
            state["response"] = "I couldn't extract the reminder details. Could you be more specific?"

        return state
