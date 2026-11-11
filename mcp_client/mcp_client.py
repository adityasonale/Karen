from __future__ import annotations
import asyncio
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client
from mcp.types import Tool
from langchain_core.tools import ToolException

from utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class MCPServerConfig:
    name: str
    transport: str  # "stdio" or "sse"
    command: list[str] = field(default_factory=list)   # stdio only
    url: str = ""
    api_key: str = ""

class MCPToolRegistry:
    def __init__(self, tools: list):
        self._tools = tools

    def get(self) -> list:
        return list(self._tools)

    def update(self, tools: list) -> None:
        self._tools = tools

def _ignore_connection_reset(loop, context) -> None:
    """Python 3.10's Windows Proactor loop logs a traceback when the server resets a
    connection that is already closing (_call_connection_lost). Harmless, so drop it;
    any other loop error is reported as usual."""
    if isinstance(context.get("exception"), ConnectionResetError):
        return
    loop.default_exception_handler(context)

class MCPClient:
    """
    MCP transports (SSE/stdio) use anyio task groups bound to the event
    loop that opened them — a session can't be used from a different loop
    (e.g. a fresh one from asyncio.run() per call), that throws
    "generator didn't stop after athrow()" / cancel-scope errors on
    teardown. So this client owns one persistent background event loop
    for its whole lifetime; every operation (connect, call, disconnect)
    is routed onto that same loop via run_coroutine_threadsafe, safe to
    call from any thread including plain sync code.
    """

    def __init__(self, server_configs: list[MCPServerConfig]):
        self._configs = server_configs
        self._sessions: dict[str, ClientSession] = {} # stores active sessions by server name
        self._exit_stack = AsyncExitStack() # manages multiple async resources (sessions, transports) in one place
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None

    def _ensure_loop(self) -> None:
        if self._loop is not None:
            return
        ready = threading.Event()

        def _run():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.set_exception_handler(_ignore_connection_reset)
            self._loop = loop
            ready.set()
            loop.run_forever()

        self._loop_thread = threading.Thread(target=_run, daemon=True, name="mcp-client-loop")
        self._loop_thread.start()
        ready.wait()

    def run_coro(self, coro):
        """Schedule a coroutine on the client's persistent loop and block for the result. Safe from any thread."""
        self._ensure_loop()
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    async def _connect_server(self, config: MCPServerConfig) -> None:
        if config.transport == "stdio":
            params = StdioServerParameters(
                command=config.command[0],
                args=config.command[1:],
            )
            read, write = await self._exit_stack.enter_async_context(
                stdio_client(params)
            )

        elif config.transport == "sse":
            headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
            read, write = await self._exit_stack.enter_async_context(
                sse_client(config.url, headers=headers)
            )
        else:
            raise ValueError(f"Unknown transport: {config.transport!r}")
        
        session = await self._exit_stack.enter_async_context(
            ClientSession(read, write)
        )
        await session.initialize()
        self._sessions[config.name] = session
        logger.info(f"MCP: connected to '{config.name}' via '{config.transport}'")

    async def connect_all(self) -> None:
        for config in self._configs:
            try:
                await self._connect_server(config)
            except Exception as e:
                logger.error(f"MCP: failed to connect to '{config.name}': {e}")

    async def list_tools(self, server_name: str | None = None) -> dict[str, list[Tool]]:
        targets = (
            {server_name: self._sessions[server_name]}
            if server_name
            else self._sessions
        )
        result: dict[str, list[Tool]] = {}
        for name, session in targets.items():
            response = await session.list_tools()
            result[name] = response.tools
        return result
    
    async def disconnect(self) -> None:
        # close() on the stack tears down every entered context in LIFO order — sessions first, then transports. No manual cleanup needed.
        await self._exit_stack.aclose() 
        self._sessions.clear()
        logger.info("MCP: all sessions closed")

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        await self.ensure_connected(server_name)
        session = self._sessions.get(server_name)
        if not session:
            raise KeyError(f"No active session for server '{server_name}'")
        try:
            result = await session.call_tool(tool_name, arguments)
        except Exception:
            # Session is dead (server closed/crashed mid-connection) — evict it so
            # the next call reconnects instead of reusing a broken session forever.
            self._sessions.pop(server_name, None)
            raise
        if result.isError:
            # The tool ran and failed (the session is fine). Raised so the
            # LangChain tool marks its ToolMessage status="error".
            raise ToolException("\n".join(getattr(block, "text", str(block)) for block in result.content))
        return result.content

    # ------------------------------------------------------------------
    # Sync-friendly wrappers — safe to call from any thread (they all
    # execute on the client's persistent loop under the hood)
    # ------------------------------------------------------------------

    def connect_all_sync(self) -> None:
        self.run_coro(self.connect_all())

    def call_tool_sync(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> Any:
        return self.run_coro(self.call_tool(server_name, tool_name, arguments))

    def list_tools_sync(self, server_name: str | None = None) -> dict[str, list[Tool]]:
        return self.run_coro(self.list_tools(server_name))

    def disconnect_sync(self) -> None:
        if self._loop is None:
            return
        self.run_coro(self.disconnect())
        self._loop.call_soon_threadsafe(self._loop.stop)

    async def ensure_connected(self, server_name: str) -> None:
        """(Re)connect to one server if there's no active session yet."""
        if server_name in self._sessions:
            return                      # already connected — do nothing
        config = next((c for c in self._configs if c.name == server_name), None)
        if config is None:
            raise KeyError(f"Unknown MCP server '{server_name}'")
        await self._connect_server(config)   # same method startup uses

    def ensure_connected_sync(self, server_name: str) -> None:
        self.run_coro(self.ensure_connected(server_name))