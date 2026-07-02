from datetime import datetime

from ..state import GraphState
from background_worker.mcp_health_checker import MCPHealthChecker


class MCPStatusAgent:
    """
    Reports the cached online/offline status of MCP servers (e.g. Veronica),
    as maintained by the background MCPHealthChecker. Reads only — never
    pings live, so this responds instantly regardless of server latency.
    """

    def __init__(self, health_checker: MCPHealthChecker | None, default_server: str = "veronica"):
        self.health_checker = health_checker
        self.default_server = default_server

    def check_node(self, state: GraphState) -> dict:
        if self.health_checker is None:
            return {"response": "No MCP servers are configured, so there's nothing to check."}

        status = self.health_checker.get_status(self.default_server)
        if status is None:
            return {"response": f"I haven't checked {self.default_server}'s status yet — try again in a moment."}

        seconds_ago = int((datetime.now() - status["checked_at"]).total_seconds())
        if status["online"]:
            return {"response": f"{self.default_server.capitalize()} is online (last checked {seconds_ago}s ago)."}
        return {"response": f"{self.default_server.capitalize()} appears to be offline (last checked {seconds_ago}s ago)."}
