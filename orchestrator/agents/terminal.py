from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from llm.client import create_chat_model
from llm.prompts import with_identity
from llm.prompts._shared import karenTerminalAgentSystem
from tools.terminal_tools import Policy
from settings import CONFIG
from ..state import GraphState
from .base import AgentBase


class TerminalAgent(AgentBase):
    """
    Read-only terminal access in the owner's projects folder — ReAct over the
    "terminal" tool group (run_command). The allowlist, path limits and secret
    denylist are enforced in tools/terminal_tools.py, not by this prompt.

    run_command is medium risk (reads private data): it runs for the owner and
    family and is refused for guests, by the gate every ReAct agent shares.
    Its output is untrusted, since files can carry injected instructions.
    """

    name = "terminal"
    description = ("user wants to check this computer or their project files: disk space, running "
                   "processes, listening ports, list/find/read files, search code, or git status/log/diff "
                   "in their projects (read-only)")
    capability = "Terminal — read-only commands in the projects folder (files, git, disk, processes)"
    tool_group = "terminal"
    untrusted_output = True

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model(), tool_registry=container.tools)

    def build(self, checkpointer):
        return self.build_react_graph(checkpointer)

    def _system_prompt(self, state: GraphState) -> str:
        roots = Policy.from_config(CONFIG.get("terminal")).describe_roots()
        return with_identity(karenTerminalAgentSystem.format(roots=roots), state.get("speaker"))

    def agent_node(self, state: GraphState) -> dict:
        messages = state.get("messages", [])

        if not messages:
            seeded = [SystemMessage(content=self._system_prompt(state)), HumanMessage(content=state["query"])]
            return {"messages": seeded + [self._invoke_with_retry(seeded)]}

        last = messages[-1]
        if isinstance(last, AIMessage) and not last.tool_calls:
            # Previous turn ended cleanly — this is a new user query
            new_human = HumanMessage(content=state["query"])
            return {"messages": [new_human, self._invoke_with_retry(messages + [new_human])]}

        # Mid ReAct loop (a ToolMessage came back) — continue
        return {"messages": [self._clean_response(self._invoke_with_retry(messages))]}
