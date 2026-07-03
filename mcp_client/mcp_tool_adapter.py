from __future__ import annotations
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import create_model, Field

from mcp_client.mcp_client import MCPClient
from utils.logger import get_logger

logger = get_logger(__name__)

def _build_args_schema(input_schema: dict) -> type:
    properties = input_schema.get("properties", {})
    required = input_schema.get("required", [])

    fields: dict[str, Any] = {}
    for prop_name, prop_def in properties.items():
        description = prop_def.get("description", "")
        is_required = prop_name in required
        fields[prop_name] = (
            str,
            Field(..., description=description) if is_required else Field("", description=description),
        )
    return create_model("ArgsSchema", **fields)

def _wrap_tool(server_name:str, tool: Any, client: MCPClient) -> StructuredTool:
    args_schema = _build_args_schema(tool.inputSchema)

    def _run_sync(**kwargs: Any) -> Any:
        return client.call_tool_sync(server_name, tool.name, kwargs)

    async def _run(**kwargs: Any) -> Any:
        return await client.call_tool(server_name, tool.name, kwargs)
    
    return StructuredTool(
        name=f"{server_name}__{tool.name}",
        description=tool.description or "",
        args_schema=args_schema,
        func=_run_sync,
        coroutine=_run,
    )

async def build_langchain_tools(client: MCPClient) -> list[StructuredTool]:
    all_tools = []
    tools_by_server = await client.list_tools()

    for server_name, tools in tools_by_server.items():
        for tool in tools:
            lc_tool = _wrap_tool(server_name, tool, client)
            all_tools.append(lc_tool)
            logger.info(f"MCP: registered tool '{lc_tool.name}'")

    return all_tools