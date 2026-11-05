"""
The one place action agents are registered.

To add an agent: write a class implementing ActionAgent (see base.py) —
name, description, from_container(), build() — and add it to ACTION_AGENTS.
The supervisor's agent list, action_handler's routing and the graph are all
generated from this list; nothing else needs editing.

Order matters only in the supervisor prompt: agents are listed to the model
in this order.
"""
from .base import ActionAgent
from .email import EmailAgent
from .mcp_status import MCPStatusAgent
from .music import MusicAgent
from .reminder import ReminderAgent
from .research import ResearchAgent
from .system import SystemAgent
from .terminal import TerminalAgent

ACTION_AGENTS: list[type[ActionAgent]] = [
    ReminderAgent,
    ResearchAgent,
    SystemAgent,
    TerminalAgent,
    MCPStatusAgent,
    EmailAgent,
    MusicAgent,
]


def agent_routes() -> dict[str, str]:
    """Every route name the supervisor may plan → its description."""
    routes: dict[str, str] = {}
    for agent in ACTION_AGENTS:
        for route, description in agent.routes().items():
            if route in routes:
                raise ValueError(f"Duplicate agent route '{route}' ({agent.__name__})")
            routes[route] = description
    return routes


def untrusted_routes() -> set[str]:
    """Routes whose output carries external content (see ActionAgent.untrusted_output)."""
    return {route for agent in ACTION_AGENTS if agent.untrusted_output for route in agent.routes()}


def supervisor_agent_list() -> str:
    """The agent list exactly as the supervisor prompt shows it."""
    return "\n".join(f"- {name}: {description}" for name, description in agent_routes().items())
