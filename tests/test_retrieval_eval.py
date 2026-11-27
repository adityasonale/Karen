"""The scoring in evaluation/retrieval/run.py: matching citations and the metrics."""
from langchain_core.documents import Document

from evaluation.retrieval.run import metrics, rank_of
from settings import CONFIG


def doc(source, heading=""):
    return Document(page_content="", metadata={"source": source, "heading_path": heading})


DOCS = [doc("fitness/routine.md", "Routine > Legs day"), doc("me/resume.pdf"), doc("fitness/routine.md", "Routine > Push day")]


def test_rank_matches_file_and_section():
    assert rank_of(["fitness/routine.md#Routine > Push day"], DOCS) == 3


def test_file_without_section_matches_any_chunk_of_it():
    assert rank_of(["fitness/routine.md"], DOCS) == 1
    assert rank_of(["me/resume.pdf"], DOCS) == 2


def test_any_expected_citation_counts():
    assert rank_of(["notes/x.md", "fitness/routine.md#Routine > Push day"], DOCS) == 3


def test_section_must_match_exactly():
    assert rank_of(["fitness/routine.md#Routine > Pull day"], DOCS) is None
    assert rank_of(["fitness/routine.md#Push day"], DOCS) is None   # heading path, not the last heading


def row(expect, ranks, best):
    return {"q": "", "expect": expect, "rank": dict(zip(("dense", "hybrid", "full"), ranks)), "best_score": best}


def test_metrics_and_cutoff(monkeypatch):
    monkeypatch.setitem(CONFIG["knowledge"], "min_rerank_score", -8)
    rows = [
        row(["a"], (1, 1, 1), 2.0),       # hit at 1, kept
        row(["a"], (2, 3, 2), -9.0),      # hit at 2, dropped by the cutoff
        row(["a"], (None, None, None), -11.0),
        row([], (None, None, None), -11.2),   # no answer, stopped
        row([], (None, None, None), -5.0),    # no answer, leaked
    ]
    m = metrics(rows)
    assert m["full"] == {"hit@1": round(1 / 3, 3), "hit@3": round(2 / 3, 3), "hit@5": round(2 / 3, 3),
                         "mrr@10": round((1 + 1 / 2) / 3, 3)}
    assert m["cutoff"] == {"min_rerank_score": -8, "answerable": 3, "kept": 1, "no_answer": 2, "stopped": 1}


def test_no_cutoff_keeps_everything_and_stops_nothing(monkeypatch):
    monkeypatch.setitem(CONFIG["knowledge"], "min_rerank_score", None)
    m = metrics([row(["a"], (1, 1, 1), -11.0), row([], (None, None, None), -11.2)])
    assert m["cutoff"] == {"min_rerank_score": None, "answerable": 1, "kept": 1, "no_answer": 1, "stopped": 0}
