"""
The tool registry: every tool Karen can call, described once.

Two sources feed it:
- Karen's own tools, declared in tools/catalog.py (LOCAL_TOOLS).
- MCP tools, read live from the MCPToolRegistry on every call, so a Veronica
  reconnect (MCPStatusAgent) shows up without a restart. Their labels come
  from config.yaml `tool_policy`; an MCP tool with no entry gets its server's
  name as its group and no labels.

Agents ask the registry for their tools by group instead of filtering by
name, and the labels (risk, untrusted output, asks the user, read-only, parallel-safe) live here rather
than in each agent. This is the base for the single agent loop: the loop will
read every tool and its labels from this one place.

Risk — what happens if the call is wrong:
- low:    no side effects, nothing private (the time, what's playing, web search)
- medium: changes the owner's own things in a way that can be undone, or reads
          their private data (play music, reminders, read email)
- high:   can't be undone, or reaches other people or the outside world (send email)

PERMISSIONS turns (who is speaking, risk) into what happens: run it, ask for
approval first, or refuse. The gate in AgentBase enforces it for every agent.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_core.tools import BaseTool

# MCP tool names are namespaced "<server>__<tool>" by mcp_tool_adapter
_SEPARATOR = "__"
_POLICY_KEYS = {"group", "risk", "untrusted_output", "asks_user", "read_only", "parallel_safe"}

RISK_LEVELS = ("low", "medium", "high")

# An MCP tool with no tool_policy entry: unknown, so the strictest level.
DEFAULT_MCP_RISK = "high"

RUN, APPROVE, REFUSE = "run", "approve", "refuse"

# relationship (core/identity.py) → risk → decision. A relationship not listed
# here is treated as a guest.
PERMISSIONS: dict[str, dict[str, str]] = {
    "owner":  {"low": RUN, "medium": RUN,    "high": APPROVE},
    "family": {"low": RUN, "medium": RUN,    "high": REFUSE},
    "guest":  {"low": RUN, "medium": REFUSE, "high": REFUSE},
}


@dataclass(frozen=True)
class ToolSpec:
    """
    - group: what the tool belongs to (reminders, system, email, music, ...).
      Agents bind tools by group; later, the loop can select tools by group.
    - risk: "low" | "medium" | "high" (see the module docstring). Decides,
      with who is speaking, whether a call runs, needs approval or is refused.
    - source: "local", or the MCP server the tool comes from.
    - untrusted_output: the result carries external content (web pages) and
      must be treated as data, never as instructions.
    - asks_user: the call is a question for the user, answered through an
      interrupt; the tool itself never executes.
    - read_only: the call changes nothing (no write, send, play or reconnect).
      Not the same as low risk: list_reminder is medium and read-only, play
      is medium and isn't.
    - parallel_safe: the call may run on a thread at the same time as other
      calls of the same reply. A separate label from read_only: a read-only
      tool can still be unsafe to run concurrently (a shell, a shared
      connection).
    Both are off by default, so an unlabelled tool is treated as changing
    things and runs alone.
    - owner_only: refused for anyone but the owner, whatever the risk table
      says (editing the owner's notes: family may run medium tools, not these).
    """

    tool: BaseTool
    group: str
    risk: str
    source: str = "local"
    untrusted_output: bool = False
    asks_user: bool = False
    read_only: bool = False
    parallel_safe: bool = False
    owner_only: bool = False

    def __post_init__(self):
        if self.risk not in RISK_LEVELS:
            raise ValueError(f"Tool '{self.tool.name}': risk must be one of {RISK_LEVELS}, got {self.risk!r}")
        # A tool reports failure by raising ToolException. The model reads the
        # message as the result, and the ToolMessage carries status="error",
        # which is how episodic memory (memory/episodic.py) tells a failed call.
        self.tool.handle_tool_error = True

    @property
    def name(self) -> str:
        return self.tool.name


class ToolRegistry:

    def __init__(self, local: list[ToolSpec], mcp_tools, policy: dict | None = None):
        """
        `mcp_tools` is anything with get() -> list of LangChain tools (the
        MCPToolRegistry). `policy` is config.yaml's `tool_policy`.
        """
        names = [spec.name for spec in local]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"Duplicate local tool names: {sorted(duplicates)}")
        self._local = list(local)
        self._mcp_tools = mcp_tools
        self._policy = _validate_policy(policy or {})

    @classmethod
    def from_config(cls, config: dict, mcp_tools) -> "ToolRegistry":
        from tools.catalog import LOCAL_TOOLS
        return cls(LOCAL_TOOLS, mcp_tools, config.get("tool_policy"))

    def register(self, spec: ToolSpec) -> None:
        """Add a local tool built at startup from a service (search_documents needs the retriever)."""
        if any(s.name == spec.name for s in self._local):
            raise ValueError(f"Duplicate local tool name: {spec.name!r}")
        self._local.append(spec)

    def specs(self) -> list[ToolSpec]:
        """Every tool available right now: local first, then the connected MCP tools."""
        mcp = [self._mcp_spec(tool) for tool in self._mcp_tools.get()]
        return self._local + mcp

    def spec(self, name: str) -> ToolSpec | None:
        return next((spec for spec in self.specs() if spec.name == name), None)

    def group(self, group: str) -> list[BaseTool]:
        """The tools in one group, in registry order."""
        return [spec.tool for spec in self.specs() if spec.group == group]

    def asking_tools(self) -> list[BaseTool]:
        """Tools whose calls are questions for the user (ask_user)."""
        return [spec.tool for spec in self.specs() if spec.asks_user]

    def decide(self, name: str, relationship: str | None) -> str:
        """
        RUN, APPROVE or REFUSE for one call by this speaker. A name the registry
        doesn't know is let through: the agent's ToolNode can only execute the
        tools it holds and answers an unknown name with an error the model reads.
        """
        spec = self.spec(name)
        if spec is None:
            return RUN
        if spec.owner_only and relationship != "owner":
            return REFUSE
        table = PERMISSIONS.get(relationship or "", PERMISSIONS["guest"])
        return table[spec.risk]

    def asks_user(self, name: str) -> bool:
        spec = self.spec(name)
        return bool(spec and spec.asks_user)

    def read_only(self, name: str) -> bool:
        """False for a name the registry doesn't know (research, check_connection)."""
        spec = self.spec(name)
        return bool(spec and spec.read_only)

    def parallel_safe(self, name: str) -> bool:
        """False for a name the registry doesn't know (research, check_connection): it runs alone."""
        spec = self.spec(name)
        return bool(spec and spec.parallel_safe)

    def _mcp_spec(self, tool: BaseTool) -> ToolSpec:
        server, sep, _ = tool.name.partition(_SEPARATOR)
        source = server if sep else "mcp"
        entry = self._policy.get(tool.name, {})
        return ToolSpec(
            tool=tool,
            group=entry.get("group", source),
            risk=entry.get("risk", DEFAULT_MCP_RISK),
            source=source,
            untrusted_output=bool(entry.get("untrusted_output", False)),
            asks_user=bool(entry.get("asks_user", False)),
            read_only=bool(entry.get("read_only", False)),
            parallel_safe=bool(entry.get("parallel_safe", False)),
        )


def _validate_policy(policy: dict) -> dict:
    """Fail at startup on a misspelt label or risk level, rather than silently skipping an approval."""
    if not isinstance(policy, dict):
        raise ValueError("tool_policy must be a mapping of tool name -> labels")
    for name, entry in policy.items():
        if not isinstance(entry, dict):
            raise ValueError(f"tool_policy.{name} must be a mapping")
        unknown = set(entry) - _POLICY_KEYS
        if unknown:
            raise ValueError(f"tool_policy.{name}: unknown keys {sorted(unknown)} (allowed: {sorted(_POLICY_KEYS)})")
        if "risk" in entry and entry["risk"] not in RISK_LEVELS:
            raise ValueError(f"tool_policy.{name}: risk must be one of {RISK_LEVELS}, got {entry['risk']!r}")
    return policy
