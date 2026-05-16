import yaml

from ..state import GraphState
from llm.llm_client import get_llm_response

with open("config.yaml", "r") as f:
    _config = yaml.safe_load(f)

# Build agents list once at startup from config
_AGENTS = _config.get("agents", [])
_AGENT_NAMES = [a["name"] for a in _AGENTS]
_AGENTS_FORMATTED = "\n".join(f"- {a['name']}: {a['description']}" for a in _AGENTS)


class SupervisorAgent:

    def supervisor_node(self, state: GraphState) -> GraphState:
        route = state.get("route", "conversation")

        if route == "conversation":
            print("[Supervisor] → conversation")
            return state

        # It's an action — classify which agent should handle it
        response = get_llm_response(
            "intent",
            "supervisor",
            state["query"],
            _AGENTS_FORMATTED,  # passed as memory field, used in prompt
        )

        intent = response.strip().lower()
        if intent not in _AGENT_NAMES:
            intent = _AGENT_NAMES[0] if _AGENT_NAMES else "general_action"

        print(f"[Supervisor] → {intent}")
        state["route"] = intent
        return state
