import threading
from datetime import datetime

from mcp_client import MCPClient
from utils.logger import get_logger

logger = get_logger(__name__)


class MCPHealthChecker:
    """
    Polls each connected MCP server's ping tool every `poll_interval` seconds
    and caches the result. Runs as a plain daemon thread — MCPClient itself
    owns the persistent event loop, so calls here just block this thread via
    call_tool_sync(). Callers read cached status via `get_status()` instead
    of pinging live.
    """

    def __init__(self, mcp_client: MCPClient, server_names: list[str], tool_name: str = "ping", poll_interval: int = 60):
        self._client = mcp_client
        self._server_names = server_names
        self._tool_name = tool_name
        self._poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.status: dict[str, dict] = {}

    def start(self):
        if not self._server_names:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="mcp-health-checker")
        self._thread.start()
        logger.info("MCPHealthChecker started — checking every %ds", self._poll_interval)

    def stop(self):
        self._stop_event.set()

    def get_status(self, server_name: str) -> dict | None:
        return self.status.get(server_name)

    def _run(self):
        self._check_all()
        while not self._stop_event.wait(self._poll_interval):
            self._check_all()

    def _check_all(self):
        for name in self._server_names:
            self._check_one(name)

    def _check_one(self, name: str):
        try:
            result = self._client.call_tool_sync(name, self._tool_name, {})
            self.status[name] = {
                "online": True,
                "message": str(result),
                "checked_at": datetime.now(),
            }
        except Exception as e:
            self.status[name] = {
                "online": False,
                "message": str(e),
                "checked_at": datetime.now(),
            }
            logger.warning("MCP health check failed for '%s': %s", name, e)
