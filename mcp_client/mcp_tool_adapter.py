from __future__ import annotations
from typing import Any, Optional

from langchain_core.tools import StructuredTool
from pydantic import create_model, Field

from mcp_client.mcp_client import MCPClient
from utils.logger import get_logger

logger = get_logger(__name__)

# JSON Schema type → Python type. Anything else (anyOf, unions, no type) → Any,
# leaving validation to the MCP server.
_JSON_TYPES: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _build_args_schema(input_schema: dict) -> type:
    """
    A Pydantic model mirroring the MCP tool's JSON Schema, so the LLM sees the
    real argument types (an integer stays an integer) and the server's defaults.
    """
    properties = input_schema.get("properties", {})
    required = input_schema.get("required", [])

    fields: dict[str, Any] = {}
    for prop_name, prop_def in properties.items():
        description = prop_def.get("description", "")
        json_type = prop_def.get("type")
        py_type = _JSON_TYPES.get(json_type, Any) if isinstance(json_type, str) else Any
        if prop_name in required:
            fields[prop_name] = (py_type, Field(..., description=description))
        else:
            default = prop_def.get("default")
            field_type = py_type if default is not None else Optional[py_type]
            fields[prop_name] = (field_type, Field(default, description=description))
    return create_model("ArgsSchema", **fields)


def _present(kwargs: dict) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None}


def _wrap_tool(server_name:str, tool: Any, client: MCPClient) -> StructuredTool:
    args_schema = _build_args_schema(tool.inputSchema)

    # Optional arguments the LLM left out arrive as None; drop them so the
    # server applies its own default.
    def _run_sync(**kwargs: Any) -> Any:
        return client.call_tool_sync(server_name, tool.name, _present(kwargs))

    async def _run(**kwargs: Any) -> Any:
        return await client.call_tool(server_name, tool.name, _present(kwargs))
    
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