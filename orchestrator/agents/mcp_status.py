from ..state import GraphState
from .base import ActionAgent
from llm.prompts import addressed
from utils.logger import get_logger

logger = get_logger(__name__)


class MCPStatusAgent(ActionAgent):
    """
    Reports whether an MCP server (e.g. Veronica) is online by pinging it
    live when the user asks. Karen deliberately does NOT background-poll
    server health — monitoring is an infrastructure concern, not a client's.
    """

    name = "mcp_status"
    description = "user wants to check if an MCP server (e.g. Veronica) is online or check its status"

    @classmethod
    def from_container(cls, container):
        return cls(mcp_client=container.mcp_client, mcp_tool_registry=container.mcp_tool_registry)

    def build(self, checkpointer):
        # A single node, no subgraph
        return self.check_node

    def __init__(self, mcp_client, mcp_tool_registry, default_server: str = "veronica"):
        self.mcp_client = mcp_client
        self.mcp_tool_registry = mcp_tool_registry
        self.default_server = default_server

    def check_node(self, state: GraphState) -> dict:
        speaker = state.get("speaker")
        if self.mcp_client is None:
            return {"response": addressed("No external systems are configured{addr} — nothing to check.", speaker)}

        server = self.default_server.capitalize()
        try:
            self.mcp_client.ensure_connected_sync(self.default_server)
            self.mcp_client.call_tool_sync(self.default_server, "ping", {})

            # Reload tools into registry so agents rebind on next call
            from mcp_client import build_langchain_tools
            tools = self.mcp_client.run_coro(build_langchain_tools(self.mcp_client))
            self.mcp_tool_registry.update(tools)
            
            return {"response": addressed("{server} is online and responding{addr}.", speaker, server=server)}
        except Exception as e:
            logger.warning("Live status check for '%s' failed: %s", self.default_server, e)
            return {"response": addressed("{server} appears to be offline{addr}.", speaker, server=server)}