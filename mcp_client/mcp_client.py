from __future__ import annotations
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client
from mcp.types import Tool

from utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class MCPServerConfig:
    name: str
    transport: str  # "stdio" or "sse"
    command: list[str] = field(default_factory=list)   # stdio only
    url: str = ""

class MCPClient:
    def __init__(self, server_configs: list[MCPServerConfig]):
        self._configs = server_configs
        self._sessions: dict[str, ClientSession] = {}
        self._exit_stack = AsyncExitStack()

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
            read, write = await self._exit_stack.enter_async_context(
                sse_client(config.url)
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
        session = self._sessions.get(server_name)
        if not session:
            raise KeyError(f"No active session for server '{server_name}'")
        result = await session.call_tool(tool_name, arguments)
        return result.content
    