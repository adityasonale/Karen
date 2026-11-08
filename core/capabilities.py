"""
What Karen can do, built at call time rather than hand-maintained.

- Karen's own capabilities come from the action agents that declare one
  (ActionAgent.capability, see orchestrator/agents/registry.py).
- External capabilities come from the live MCP tool registry, grouped by
  server. The registry is refreshed when a server reconnects (MCPStatusAgent),
  so this always reflects the tools Karen can actually call right now. A
  configured server with no tools loaded is reported as unavailable.

Two renderings feed the prompts:
- known_systems(): the "Known Systems" block appended to the persona's
  system prompt, so conversation knows what Karen and each server can do.
- action_capabilities(): the flat list for the router's rule "using or
  querying any of these capabilities is an action" — Karen's own and the
  external tools.
"""
from collections import defaultdict

from orchestrator.agents.registry import ACTION_AGENTS
from llm.prompts._shared import karenKnownSystems

# MCP tool names are namespaced "<server>__<tool>" by mcp_tool_adapter
_SEPARATOR = "__"
_MAX_DESCRIPTION = 120


def _short(description: str) -> str:
    """First sentence/line of an MCP tool description, capped — enough for a prompt."""
    text = (description or "").strip().split("\n", 1)[0]
    text = text.split(". ", 1)[0].rstrip(".")
    return text if len(text) <= _MAX_DESCRIPTION else text[: _MAX_DESCRIPTION - 1].rstrip() + "…"


class CapabilityCatalog:

    def __init__(self, mcp_tool_registry, mcp_servers: list[str], agents=ACTION_AGENTS):
        self._registry = mcp_tool_registry
        self._servers = list(mcp_servers)   # configured MCP server names (config.yaml)
        self._agents = agents

    def internal(self) -> list[str]:
        return [agent.capability for agent in self._agents if agent.capability]

    def external(self) -> dict[str, list[str]]:
        """{server: ["tool — what it does", ...]} for every configured server (empty list = no tools loaded)."""
        tools_by_server: dict[str, list[str]] = defaultdict(list)
        for tool in self._registry.get():
            server, sep, tool_name = tool.name.partition(_SEPARATOR)
            if not sep:
                continue
            summary = _short(tool.description)
            tools_by_server[server].append(f"{tool_name} — {summary}" if summary else tool_name)

        servers = self._servers + [s for s in tools_by_server if s not in self._servers]
        return {server: tools_by_server.get(server, []) for server in servers}

    def known_systems(self) -> str:
        lines = []
        for server, tools in self.external().items():
            if tools:
                lines.append(f"- {server.capitalize()}: an MCP server Karen connects to. Provides: {'; '.join(tools)}")
            else:
                lines.append(
                    f"- {server.capitalize()}: an MCP server Karen connects to — not connected right now, "
                    f"so its tools are unavailable"
                )
        return karenKnownSystems.format(
            internal="; ".join(self.internal()) or "none",
            external="\n".join(lines) or "none",
        )

    def action_capabilities(self) -> str:
        # Karen's own capabilities too: without them the router read "what time
        # is it?" and "latest news on X" as conversation, since only Veronica's
        # tools were listed (measured with evaluation/bench_routing.py).
        external = [tool for tools in self.external().values() for tool in tools]
        return "; ".join(self.internal() + external)
