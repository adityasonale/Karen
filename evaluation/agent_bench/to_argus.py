"""
Upload agent bench results to Argus (self-hosted Langfuse) as experiments.

    python evaluation/agent_bench/to_argus.py evaluation/results/agents-main-*.json

Upload each file once (a second upload adds a second run of the same name).
Nothing is re-run: each results file becomes one experiment run on the dataset
"karen-agent-bench" (one item per case in dataset.yaml, kept in sync on every
upload). Per case, over its runs:
  pass_rate   passed runs / runs
  pass_all    1 if every run passed (its mean over cases is pass^k)
  llm_calls, tokens_in, tokens_out, wall_s   means
  tools_ok    runs with the right tool calls / runs (cases that check tools)
and per experiment pass^1, pass^k and tool_accuracy. A case's trace joins the session of its
first run (results with thread_id), next to that run's LLM calls.

Needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST in .env
(Argus's project keys). Runs from the Karen repo root.
"""
import json
import math
import statistics
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langfuse import Evaluation, Langfuse, get_client, propagate_attributes

HERE = Path(__file__).resolve().parent
DATASET = "karen-agent-bench"


def sync_dataset(langfuse: Langfuse, cases: list[dict]) -> None:
    """One item per case, its id stable, so every run's results line up per case."""
    langfuse.create_dataset(name=DATASET, description="Karen's agent bench (evaluation/agent_bench/dataset.yaml)")
    for case in cases:
        langfuse.create_dataset_item(
            dataset_name=DATASET,
            id=f"{DATASET}-{case['id']}",
            input={k: case[k] for k in ("query", "history", "speaker", "approve", "answers", "results") if k in case},
            expected_output=case.get("expect") or {},
            metadata={"case": case["id"], "tags": case.get("tags", [])},
        )


def upload(langfuse: Langfuse, path: Path) -> None:
    result = json.loads(path.read_text(encoding="utf-8"))
    by_case: dict[str, list[dict]] = {}
    for r in result["records"]:
        by_case.setdefault(r["id"], []).append(r)

    items = [i for i in langfuse.get_dataset(DATASET).items if i.metadata["case"] in by_case]

    def task(*, item, **kwargs):
        runs = by_case[item.metadata["case"]]
        if thread := runs[0].get("thread_id"):
            with propagate_attributes(session_id=thread):   # also sets it on this item's span
                pass
        return {"replies": [r["reply"] for r in runs],
                "runs": [{"run": r["run"], "passed": r["passed"], "failures": r["failures"],
                          "tools": [c["tool"] for c in r["calls"]], "thread_id": r.get("thread_id")}
                         for r in runs]}

    def scores(*, input, output, metadata=None, **kwargs):
        runs = by_case[metadata["case"]]
        failures = "; ".join(f"run {r['run']}: {', '.join(r['failures'])}" for r in runs if r["failures"])
        mean = lambda key: statistics.mean(r[key] for r in runs)
        tools = [r["tools_ok"] for r in runs if r.get("tools_ok") is not None]
        return ([Evaluation(name="tools_ok", value=sum(tools) / len(tools))] if tools else []) + [
            Evaluation(name="pass_rate", value=sum(r["passed"] for r in runs) / len(runs), comment=failures or None),
            Evaluation(name="pass_all", value=float(all(r["passed"] for r in runs))),
            Evaluation(name="llm_calls", value=mean("llm_calls")),
            Evaluation(name="tokens_in", value=mean("tokens_in")),
            Evaluation(name="tokens_out", value=mean("tokens_out")),
            Evaluation(name="wall_s", value=mean("wall_s")),
        ]

    def overall(*, item_results, **kwargs):
        k = min(len(rs) for rs in by_case.values())
        # Same as run.py: right tool calls over runs that check tools
        tools = [r["tools_ok"] for r in result["records"] if r.get("tools_ok") is not None]
        return ([Evaluation(name="tool_accuracy", value=sum(tools) / len(tools))] if tools else []) + [
            Evaluation(name="pass^1", value=sum(r["passed"] for r in result["records"]) / len(result["records"])),
            # Same estimate as run.py: C(passed, k) / C(runs, k) per case
            Evaluation(name=f"pass^{k}", value=statistics.mean(
                math.comb(sum(r["passed"] for r in rs), k) / math.comb(len(rs), k) for rs in by_case.values())),
        ]

    run_name = f"{result['label']} {result['when']}"
    langfuse.run_experiment(
        name=DATASET, run_name=run_name, data=items, task=task, evaluators=[scores], run_evaluators=[overall],
        max_concurrency=1,
        metadata={"label": result["label"], "commit": result["commit"], "model": result["model"],
                  "runs": str(result["runs"]), "file": path.name,
                  "real_tools": str(result.get("real_tools", False))},
    )
    print(f"uploaded {path.name} as '{run_name}' ({len(items)} cases)")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    load_dotenv()
    langfuse = get_client()
    if not langfuse.auth_check():
        sys.exit("Argus refused the keys or isn't running (LANGFUSE_* in .env, docker compose up in ../argus).")
    sync_dataset(langfuse, yaml.safe_load((HERE / "dataset.yaml").read_text(encoding="utf-8"))["cases"])
    for path in sys.argv[1:]:
        upload(langfuse, Path(path))
    langfuse.flush()


if __name__ == "__main__":
    main()
