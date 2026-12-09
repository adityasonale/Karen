"""
The note tools as the loop runs them (ToolNode in a graph, state injected), and
the owner_only gate in the tool registry.
"""
import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from core.tools import REFUSE, RUN, ToolRegistry, ToolSpec
from orchestrator.state import GraphState
from tools.note_tools import make_note_tools
from tests.test_vault import ROUTINE, git  # noqa: F401 (the vault fixture's git helper)
from document_services.vault import Vault

OWNER = {"id": "owner", "relationship": "owner"}
FAMILY = {"id": "mum", "relationship": "family"}


class NoMCP:
    def get(self):
        return []


@pytest.fixture
def specs(tmp_path):
    root = tmp_path / "vault"
    (root / "fitness").mkdir(parents=True)
    (root / "fitness" / "routine.md").write_text(ROUTINE, encoding="utf-8")
    return {s.name: s for s in make_note_tools(Vault(str(root)))}, root


def call(spec, args, speaker):
    builder = StateGraph(GraphState)
    builder.add_node("tools", ToolNode([spec.tool]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    tc = {"name": spec.name, "args": args, "id": "c1", "type": "tool_call"}
    msg = builder.compile().invoke({"speaker": speaker, "messages": [AIMessage(content="", tool_calls=[tc])]})
    return msg["messages"][-1]


def test_the_model_never_sees_the_state(specs):
    tools, _ = specs
    for spec in tools.values():
        assert "state" not in spec.tool.tool_call_schema.model_json_schema()["properties"]


def test_labels(specs):
    tools, _ = specs
    assert {n for n, s in tools.items() if s.owner_only} == {"create_note", "append_to_note", "update_section"}
    assert {n for n, s in tools.items() if s.read_only} == {"list_notes", "read_note"}
    assert tools["read_note"].untrusted_output


def test_owner_reads_and_changes(specs):
    tools, root = specs
    assert "Bench press" in call(tools["read_note"], {"path": "fitness/routine.md"}, OWNER).content
    call(tools["update_section"], {"path": "fitness/routine.md", "section": "Goals", "content": "- Bench 85 kg"}, OWNER)
    assert "- Bench 85 kg" in (root / "fitness" / "routine.md").read_text(encoding="utf-8")


def test_family_cant_read_an_owner_note_or_change_anything(specs):
    tools, root = specs
    reply = call(tools["read_note"], {"path": "fitness/routine.md"}, FAMILY)
    assert reply.status == "error" and "no note" in reply.content
    reply = call(tools["append_to_note"], {"path": "fitness/routine.md", "text": "hacked"}, FAMILY)
    assert reply.status == "error" and "Only the owner" in reply.content
    assert "hacked" not in (root / "fitness" / "routine.md").read_text(encoding="utf-8")


def test_vault_errors_come_back_as_tool_errors(specs):
    tools, _ = specs
    reply = call(tools["update_section"], {"path": "../x.md", "section": "a", "content": "b"}, OWNER)
    assert reply.status == "error" and "isn't a note path" in reply.content


def test_gate_refuses_owner_only_tools_to_everyone_but_the_owner(specs):
    tools, _ = specs
    registry = ToolRegistry(list(tools.values()), NoMCP())
    assert registry.decide("update_section", "owner") == RUN
    for who in ("family", "guest", None, "stranger"):
        assert registry.decide("update_section", who) == REFUSE
    assert registry.decide("read_note", "family") == RUN    # reads: medium, filtered by access instead
