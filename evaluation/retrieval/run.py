"""
Retrieval eval: does document search put the right note section on top?

Runs the golden questions (in the vault, .karen/retrieval_eval.yaml: they
describe private notes, so they don't live in this repo) against the document
index, as the owner, and scores three stages of the pipeline:
  dense   — embedding search alone
  hybrid  — dense + BM25, weighted RRF (as the retriever does it)
  full    — hybrid + the cross-encoder reranker (what search_documents returns)
Metrics: hit@1/3/5 and MRR@10 over the answerable questions, and for the
no-match cutoff (knowledge.min_rerank_score, if one is set): how many answerable
questions it keeps and how many no-answer questions it stops.

Each embedding model is indexed into its own collection (eval_<model>), with
the same chunks for every model (chunked with the configured tokenizer), so
only the embedder differs; Karen's karen_docs is never touched. Re-runs only
embed changed files. Models run on the CPU, leaving the GPU to llm-server.

    python evaluation/retrieval/run.py                         # the configured model
    python evaluation/retrieval/run.py --models sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-m3
    python evaluation/retrieval/run.py --misses                # also list what each miss returned

Needs the Qdrant server. Results: evaluation/results/retrieval-<label>-<time>.json (gitignored).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

import yaml
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from document_services.hybrid_retriever import HybridRetriever
from document_services.indexer import DENSE, DocumentIndex, document_roots, visible_access
from document_services.reranker import LocalReranker
from settings import CONFIG, MINILM_CONFIG, QDRANT_URL

RESULTS = Path("evaluation/results")
STAGES = ("dense", "hybrid", "full")
TOP = 10


def load_questions(path: Path) -> list[dict]:
    questions = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    for q in questions:
        q["expect"] = q.get("expect") or []
    return questions


def citation(doc) -> str:
    heading = doc.metadata.get("heading_path")
    return f"{doc.metadata['source']}#{heading}" if heading else doc.metadata["source"]


def rank_of(expect: list[str], docs) -> int | None:
    """1-based rank of the first doc matching any expected citation, or None."""
    for rank, doc in enumerate(docs, start=1):
        for e in expect:
            if (citation(doc) == e) if "#" in e else (doc.metadata["source"] == e):
                return rank
    return None


class Embedder:
    """A sentence-transformers model on the CPU; queries get the model's "query" prompt if it has one."""

    def __init__(self, name: str):
        self.model = SentenceTransformer(name, device="cpu")
        self.query_prompt = "query" if "query" in (self.model.prompts or {}) else None
        self.dim = self.model.get_sentence_embedding_dimension()

    def doc(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def query(self, text: str) -> list[float]:
        return self.model.encode(text, prompt_name=self.query_prompt, normalize_embeddings=True).tolist()


def evaluate_model(name: str, questions: list[dict], client, reranker, count_tokens) -> dict:
    t0 = time.perf_counter()
    embedder = Embedder(name)
    load_s = time.perf_counter() - t0
    collection = "eval_" + "".join(c if c.isalnum() else "_" for c in name.split("/")[-1].lower())
    index = DocumentIndex(client, collection, embedder.doc, count_tokens, embed_model=name,
                          embedding_dim=embedder.dim, chunk_tokens=CONFIG["knowledge"]["chunk_tokens"])
    t0 = time.perf_counter()
    report = index.sync(document_roots(CONFIG))
    index_s = time.perf_counter() - t0
    if report.failed:
        print(f"  ! couldn't index: {report.failed}")

    hs = CONFIG["hybrid_search"]
    owner = visible_access("owner")
    hybrid = HybridRetriever(client, embedder.query, collection, k=TOP, retrieval_k=hs["retrieval_k"],
                             bm25_weight=hs["bm25_weight"], semantic_weight=hs["semantic_weight"])
    full = HybridRetriever(client, embedder.query, collection, k=TOP, retrieval_k=hs["retrieval_k"],
                           bm25_weight=hs["bm25_weight"], semantic_weight=hs["semantic_weight"], reranker=reranker)

    rows = []
    t0 = time.perf_counter()
    for q in questions:
        dense_points = client.query_points(collection, query=embedder.query(q["q"]), using=DENSE, limit=TOP).points
        dense_docs = [HybridRetriever._document(p) for p in dense_points]
        by_stage = {"dense": dense_docs, "hybrid": hybrid.search(q["q"], owner), "full": full.search(q["q"], owner)}
        scores = [d.metadata["score"] for d in by_stage["full"] if d.metadata.get("score") is not None]
        rows.append({
            "q": q["q"], "expect": q["expect"],
            "rank": {s: (rank_of(q["expect"], docs) if q["expect"] else None) for s, docs in by_stage.items()},
            "top3": {s: [citation(d) for d in docs[:3]] for s, docs in by_stage.items()},
            "best_score": max(scores, default=None),
        })
    query_s = (time.perf_counter() - t0) / max(len(questions), 1)
    return {"model": name, "collection": collection, "dim": embedder.dim, "load_s": round(load_s, 1),
            "index_s": round(index_s, 1), "chunks_embedded": report.chunks_embedded,
            "s_per_question": round(query_s, 3), "metrics": metrics(rows), "questions": rows}


def metrics(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["expect"]]
    none = [r for r in rows if not r["expect"]]
    n = max(len(answerable), 1)
    out = {}
    for s in STAGES:
        ranks = [r["rank"][s] for r in answerable]
        out[s] = {f"hit@{k}": round(sum(1 for x in ranks if x and x <= k) / n, 3) for k in (1, 3, 5)}
        out[s]["mrr@10"] = round(sum(1 / x for x in ranks if x) / n, 3)
    cutoff = CONFIG["knowledge"]["min_rerank_score"]
    kept = [r for r in answerable if passes(r, cutoff)]
    stopped = [r for r in none if not passes(r, cutoff)]
    out["cutoff"] = {"min_rerank_score": cutoff, "answerable": len(answerable), "kept": len(kept),
                     "no_answer": len(none), "stopped": len(stopped)}
    return out


def passes(row: dict, cutoff: float | None) -> bool:
    """Whether search_documents would hand this question's passages to the model (None: no cutoff)."""
    if cutoff is None:
        return True
    return row["best_score"] is not None and row["best_score"] >= cutoff


def print_report(results: list[dict], show_misses: bool) -> None:
    for res in results:
        m = res["metrics"]
        print(f"\n{res['model']}  (dim {res['dim']}, load {res['load_s']} s, index {res['index_s']} s "
              f"for {res['chunks_embedded']} chunks, {res['s_per_question']} s/question)")
        print(f"  {'stage':8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'mrr@10':>7}")
        for s in STAGES:
            print(f"  {s:8} {m[s]['hit@1']:6.3f} {m[s]['hit@3']:6.3f} {m[s]['hit@5']:6.3f} {m[s]['mrr@10']:7.3f}")
        c = m["cutoff"]
        print(f"  cutoff {c['min_rerank_score']}: kept {c['kept']}/{c['answerable']} answerable, "
              f"stopped {c['stopped']}/{c['no_answer']} no-answer")
        if show_misses:
            for r in res["questions"]:
                miss = r["expect"] and r["rank"]["full"] != 1
                # With no cutoff every no-answer question reaches the model by design: not a leak.
                leak = not r["expect"] and c["min_rerank_score"] is not None and passes(r, c["min_rerank_score"])
                dropped = r["expect"] and not passes(r, c["min_rerank_score"])
                if miss or leak or dropped:
                    why = "leaked" if leak else ("dropped by cutoff" if dropped else f"rank {r['rank']['full']}")
                    best = "none" if r["best_score"] is None else f"{r['best_score']:.2f}"
                    print(f"    - {r['q']}  [{why}, best {best}]")
                    print(f"        expected {r['expect']}")
                    print(f"        got      {r['top3']['full']}")


def main():
    vault = (CONFIG.get("vault") or {}).get("path")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=Path(vault) / ".karen" / "retrieval_eval.yaml" if vault else None)
    p.add_argument("--models", nargs="+", default=[MINILM_CONFIG["model_path"]])
    p.add_argument("--reranker", default=CONFIG["reranker"]["model"], help="cross-encoder for the full stage")
    p.add_argument("--min-score", type=float, default=CONFIG["knowledge"]["min_rerank_score"],
                   help="no-match cutoff to score (default: knowledge.min_rerank_score)")
    p.add_argument("--label", default="run")
    p.add_argument("--misses", action="store_true", help="list each miss with what came back")
    args = p.parse_args()
    if not args.dataset or not args.dataset.exists():
        sys.exit(f"No golden questions at {args.dataset} (set vault.path, or pass --dataset).")

    questions = load_questions(args.dataset)
    client = QdrantClient(url=QDRANT_URL)
    tokenizer = AutoTokenizer.from_pretrained(MINILM_CONFIG["model_path"])

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    reranker = LocalReranker(args.reranker)
    CONFIG["knowledge"]["min_rerank_score"] = args.min_score   # what metrics() and the report score against
    print(f"{len(questions)} questions from {args.dataset}; reranker {args.reranker}, cutoff {args.min_score}")
    results = []
    for name in args.models:
        try:
            results.append(evaluate_model(name, questions, client, reranker, count_tokens))
        except Exception as e:   # one model that won't load shouldn't sink the comparison
            print(f"\n{name}: FAILED — {type(e).__name__}: {str(e).splitlines()[0]}")
            continue
        print_report(results[-1:], args.misses)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"retrieval-{args.label}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"dataset": str(args.dataset), "reranker": args.reranker, "min_score": args.min_score,
                               "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
