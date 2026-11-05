"""
Karen's own tools and their labels — the local half of the tool registry
(core/tools.py). MCP tools are labelled in config.yaml `tool_policy` instead.

To add a local tool: write it as a LangChain @tool (its docstring is what the
LLM reads), then add one ToolSpec here with its group and risk (low / medium /
high, defined in core/tools.py). Order within a group is the order the LLM
sees the tools in.
"""
from core.tools import ToolSpec
from tools.interaction_tools import ask_user
from tools.reminder_tools import create_reminder, list_reminder, update_reminder, delete_reminder
from tools.search_tools import search_tool
from tools.system_tools import current_time, current_date, battery_status
from tools.terminal_tools import run_command

LOCAL_TOOLS: list[ToolSpec] = [
    # The owner's own schedule: private and changeable, all reversible enough.
    ToolSpec(create_reminder, group="reminders", risk="medium"),
    ToolSpec(list_reminder, group="reminders", risk="medium"),
    ToolSpec(update_reminder, group="reminders", risk="medium"),
    ToolSpec(delete_reminder, group="reminders", risk="medium"),

    ToolSpec(current_time, group="system", risk="low"),
    ToolSpec(current_date, group="system", risk="low"),
    ToolSpec(battery_status, group="system", risk="low"),

    # Read-only commands in the projects folder: private data, so medium (owner and
    # family run it, guests are refused). File contents can carry injection: untrusted.
    # Anything that changes state must get its own tool at risk high.
    ToolSpec(run_command, group="terminal", risk="medium", untrusted_output=True),

    # Answered by an interrupt (AgentBase.ask_node), never executed.
    ToolSpec(ask_user, group="interaction", risk="low", asks_user=True),

    # Results are web content: untrusted.
    ToolSpec(search_tool, group="research", risk="low", untrusted_output=True),
]
