"""
search_documents, run the way the loop runs it: through LangGraph's ToolNode
with the graph state, so the speaker is injected, never chosen by the model.
"""
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from orchestrator.state import GraphState
from tools.document_tools import NO_MATCH, make_search_documents


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.calls = []

    def search(self, query, access):
        self.calls.append((query, access))
        return self.docs


def push_day(score=1.5):
    return Document(page_content="Workout routine > Push day\nBench press 4 x 6",
                    metadata={"source": "fitness/workout-routine.md",
                              "heading_path": "Workout routine > Push day", "score": score})


def run(tool, state, query="what's on push day?"):
    # ToolNode only runs inside a graph (as in the loop), so wrap it in a one-node one.
    builder = StateGraph(GraphState)
    builder.add_node("tools", ToolNode([tool]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    call = {"name": "search_documents", "args": {"query": query}, "id": "call-1", "type": "tool_call"}
    result = builder.compile().invoke({**state, "messages": [AIMessage(content="", tool_calls=[call])]})
    return result["messages"][-1].content


def test_the_model_cant_see_or_set_the_state():
    tool = make_search_documents(FakeRetriever([]), min_score=-8)
    assert set(tool.tool_call_schema.model_json_schema()["properties"]) == {"query"}


def test_access_comes_from_the_speaker_in_state():
    retriever = FakeRetriever([push_day()])
    tool = make_search_documents(retriever, min_score=-8)
    run(tool, {"speaker": {"id": "owner", "relationship": "owner"}, "thread_id": "t1"})
    run(tool, {"speaker": {"id": "mum", "relationship": "family"}, "thread_id": "t1"})
    run(tool, {"thread_id": "t1"})   # no speaker: public only
    assert [access for _, access in retriever.calls] == [
        ("owner", "family", "public"), ("family", "public"), ("public",)]


def test_result_cites_file_and_section():
    tool = make_search_documents(FakeRetriever([push_day()]), min_score=-8)
    out = run(tool, {"speaker": {"relationship": "owner"}})
    assert "[fitness/workout-routine.md#Workout routine > Push day]" in out
    assert "Bench press 4 x 6" in out


def test_low_reranker_score_is_no_match_with_a_cutoff():
    tool = make_search_documents(FakeRetriever([push_day(score=-11.2)]), min_score=-8)
    assert run(tool, {"speaker": {"relationship": "owner"}}) == NO_MATCH


def test_without_a_cutoff_the_model_gets_low_scored_passages():
    tool = make_search_documents(FakeRetriever([push_day(score=-11.2)]), min_score=None)
    assert "Bench press" in run(tool, {"speaker": {"relationship": "owner"}})


def test_without_a_cutoff_an_empty_search_is_still_no_match():
    tool = make_search_documents(FakeRetriever([]), min_score=None)
    assert run(tool, {"speaker": {"relationship": "owner"}}) == NO_MATCH


def test_nothing_found_is_no_match():
    tool = make_search_documents(FakeRetriever([]), min_score=-8)
    assert run(tool, {"speaker": {"relationship": "owner"}}) == NO_MATCH


def test_unscored_results_are_not_gated():
    doc = push_day()
    del doc.metadata["score"]   # reranker off
    tool = make_search_documents(FakeRetriever([doc]), min_score=-8)
    assert "Bench press" in run(tool, {"speaker": {"relationship": "owner"}})


def test_search_syncs_the_index_first():
    order = []
    retriever = FakeRetriever([push_day()])
    retriever.search = lambda q, a: order.append("search") or [push_day()]
    tool = make_search_documents(retriever, min_score=None, refresh=lambda: order.append("sync"))
    run(tool, {"speaker": {"relationship": "owner"}})
    assert order == ["sync", "search"]


def test_a_failed_sync_still_searches():
    def broken():
        raise RuntimeError("qdrant hiccup")
    tool = make_search_documents(FakeRetriever([push_day()]), min_score=None, refresh=broken)
    assert "Bench press" in run(tool, {"speaker": {"relationship": "owner"}})
