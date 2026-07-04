from langchain_core.tools import tool


@tool
def ask_user(question: str) -> str:
    """Ask the user a clarifying question when information needed to
    complete the task is missing. Use this instead of guessing."""
    # Never executes — the graph intercepts ask_user calls in ask_node
    # and answers them via interrupt() before any ToolNode sees them.
    return ""