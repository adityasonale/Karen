"""
Agent benchmark: does Karen do the right thing, end to end, and at what cost?

Runs the cases in dataset.yaml through VirtualAssistant.run() (the one entry
point every interface uses) with the real prompts and the real model, but with
every tool replaced by a fake that has the same name, description and argument
schema, records the call and returns a canned result. Nothing is sent, played,
scheduled or written to data/karen.db.

Cases are scored on behaviour (tools run with which arguments, in which order,
approvals and questions asked, the reply), never on routes or agent names, so
the same cases score the current graph and the single agent loop. Per case it
also records LLM calls, tokens and wall time. The report adds tool accuracy (the
share of runs whose tool calls were right, whatever the reply said, over cases
that expect calls or no calls).

Like bench_routing.py, it tests the checkout in the CURRENT DIRECTORY:

    cd ~/projects/Karen                         # main: router + supervisor
    python evaluation/agent_bench/run.py --label main
    cd ~/projects/Karen-single-loop             # the single loop branch
    python ../Karen/evaluation/agent_bench/run.py --label loop
    python evaluation/agent_bench/run.py --compare evaluation/results/agents-main-*.json evaluation/results/agents-loop-*.json

Upload a results file to Argus as an experiment with evaluation/agent_bench/to_argus.py.

--real-tools runs the read-only tools for real (time, battery, list reminders,
terminal, web search, Veronica's read_emails, search_track, now_playing, ping)
to measure real tool latency. Tools that change something stay fake. A case's
canned results still win, and "Now" is the real clock, so cases that check
canned content (reply_has, args from a canned list) can fail: read latency and
calls from these runs, not the pass rate. Needs Veronica running.

Needs llm-server and the gateway running (not Veronica, Redis or Qdrant).
Requests use BENCH_API_KEY (falling back to LLM_SERVER_API_KEY).
Veronica's tool schemas come from veronica_tools.json, a snapshot of its
FastMCP server; refresh it when Veronica's tools change.
"""
import argparse
import dataclasses
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.getcwd())   # the checkout under test, not this file's repo
# Agents print "→"; a piped Windows stdout is cp1252 and would crash the turn.
sys.stdout.reconfigure(encoding="utf-8")

import yaml

import settings
# Before anything imports llm.client, which reads the key at import time.
settings.LLM_SERVER_API_KEY = os.getenv("BENCH_API_KEY") or settings.LLM_SERVER_API_KEY

from langchain_core.tools import StructuredTool, ToolException
from langchain_openai.chat_models.base import BaseChatOpenAI

from core.assistant import VirtualAssistant
from mcp_client import MCPClient, MCPServerConfig
from core.identity import ProfileDirectory
from core.tools import ToolRegistry, ToolSpec
from mcp_client import MCPToolRegistry
from mcp_client.mcp_tool_adapter import _build_args_schema
from memory import Memory
from tools.catalog import LOCAL_TOOLS
from tools.document_tools import make_search_documents
from tools.note_tools import make_note_tools
from utils import wrap_untrusted
import orchestrator.loop


class _BenchClock(datetime):
    """The prompt's "Now" matches the canned results: 6:42 PM, Tuesday, November 17, 2026."""
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 11, 17, 18, 42)



HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
MCP_SERVER = "veronica"
FALLBACK_ANSWER = "Never mind, cancel it."
MAX_INTERRUPTS = 6


# ---------------------------------------------------------------- canned tool results

def _slug(text) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")


# The note read_note returns (canned): the vault's dummy routine, shortened.
BENCH_ROUTINE = """---
type: routine
access: owner
---
# Workout routine

Push / Pull / Legs, 6 days a week, Sunday off.

## Push day

| Exercise | Sets × reps | Weight | Rest |
|---|---|---|---|
| Bench press | 4 × 6–8 | 60 kg | 2–3 min |
| Overhead press | 3 × 8–10 | 35 kg | 2 min |

## Legs day

| Exercise | Sets × reps | Weight | Rest |
|---|---|---|---|
| Back squat | 4 × 6–8 | 80 kg | 3 min |

## Goals

- Bench press 80 kg × 5 by March 2027
- Squat 100 kg × 5 by March 2027
"""

DEFAULT_RESULTS = {
    "create_reminder": lambda a: f"Reminder '{a.get('title')}' set for {a.get('due_date') or 'November 17, 2026'} at {a.get('due_time')}.",
    "list_reminder": lambda a: ("[7] Dentist appointment — November 18, 2026 at 10:00 AM\n"
                                "[9] Pay rent — November 20, 2026 at 09:00 AM"),
    "update_reminder": lambda a: f"Reminder {a.get('reminder_id')} updated.",
    "delete_reminder": lambda a: f"Reminder {a.get('reminder_id')} has been cancelled.",
    "current_time": lambda a: "6:42 PM",
    "current_date": lambda a: "Tuesday, November 17, 2026",
    "battery_status": lambda a: "Battery at 64%, not charging, about 3 hours left.",
    "run_command": lambda a: "On branch main\nYour branch is up to date with 'origin/main'.\n\nnothing to commit, working tree clean",
    "search_tool": lambda a: [{"title": f"About {a.get('query')}", "url": "https://example.com/result",
                               "snippet": f"About {a.get('query')}: no notable news found this week."}],
    "ping": lambda a: "veronica online",
    "read_emails": lambda a: [
        {"id": "m1", "from": "Rahul Mehta <rahul@example.com>", "subject": "Weekend trip",
         "date": "Tue, 17 Nov 2026 08:12", "snippet": "Are you in for the Lonavala trip this weekend? Leaving Saturday 7 am."},
        {"id": "m2", "from": "HDFC Bank <alerts@example-bank.com>", "subject": "Statement ready",
         "date": "Mon, 16 Nov 2026 10:00", "snippet": "Your October statement is ready."},
    ],
    "send_email": lambda a: {"id": "18c2f0a1", "threadId": "18c2f0a1"},
    "search_track": lambda a: [{"name": str(a.get("query")).title(), "artists": "Various",
                                "album": str(a.get("query")).title(), "uri": f"spotify:track:{_slug(a.get('query'))}"}],
    "play": lambda a: {"status": "playing", "uri": a.get("uri") or "resumed"},
    "pause": lambda a: {"status": "paused"},
    "next_track": lambda a: {"status": "skipped"},
    "add_to_queue": lambda a: {"status": "queued", "uri": a.get("uri")},
    "now_playing": lambda a: {"track": "Blinding Lights", "artists": "The Weeknd", "uri": "spotify:track:blinding-lights"},
    "search_documents": lambda a: wrap_untrusted(
        "[fitness/workout-routine.md#Workout routine > Push day]\nWorkout routine > Push day\n"
        "| Bench press | 4 × 6–8 | 60 kg | 2–3 min |\n| Overhead press | 3 × 8–10 | 35 kg | 2 min |\n"
        "| Triceps pushdown | 3 × 12 | 25 kg | 60 s |\n\n"
        "[fitness/workout-routine.md#Workout routine > Legs day]\nWorkout routine > Legs day\n"
        "| Back squat | 4 × 6–8 | 80 kg | 3 min |\n| Leg press | 3 × 10–12 | 140 kg | 2 min |", "documents"),
    "list_notes": lambda a: "fitness/workout-routine.md\nplans/japan-trip.md",
    "read_note": lambda a: wrap_untrusted(BENCH_ROUTINE, "note"),
    "create_note": lambda a: f"Create {a.get('path')}.",
    "append_to_note": lambda a: f"Add to {a.get('path')}" + (f" ({a['section']})" if a.get("section") else "") + ".",
    "update_section": lambda a: f"Update {a.get('path')} ({a.get('section')}).",
}


# Tool name -> the real tool, for the ones --real-tools runs for real
REAL: dict = {}


class Recorder:
    """The tool calls of the case being run, and its canned-result overrides."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset({})

    def reset(self, overrides: dict):
        self.calls: list[dict] = []
        self.overrides = overrides or {}

    def call(self, name: str, args: dict):
        short = name.split("__")[-1]
        args = {k: v for k, v in args.items() if v is not None}
        with self._lock:
            self.calls.append({"tool": name, "args": args})
        override = self.overrides.get(short, self.overrides.get(name))
        if isinstance(override, dict) and set(override) == {"error"}:
            raise ToolException(override["error"])
        if override is not None:
            return override
        return REAL[name](args) if name in REAL else DEFAULT_RESULTS[short](args)


RECORDER = Recorder()


def _fake(name: str, description: str, args_schema, as_text: bool) -> StructuredTool:
    def run(**kwargs):
        result = RECORDER.call(name, kwargs)
        # MCP results arrive as text; local tools return what the real one does.
        return json.dumps(result) if as_text and not isinstance(result, str) else result
    return StructuredTool(name=name, description=description, args_schema=args_schema, func=run)


def fake_local_specs() -> list:
    return [dataclasses.replace(spec, tool=_fake(spec.name, spec.tool.description, spec.tool.args_schema, as_text=False))
            for spec in LOCAL_TOOLS]


def fake_mcp_tools() -> list:
    snapshot = json.loads((HERE / "veronica_tools.json").read_text(encoding="utf-8"))
    return [_fake(f"{MCP_SERVER}__{t['name']}", t["description"] or "", _build_args_schema(t["inputSchema"]), as_text=True)
            for t in snapshot]


def use_real_tools() -> None:
    """Fill REAL with the read-only tools: local ones by their spec, Veronica's by tool_policy."""
    for spec in LOCAL_TOOLS:
        if spec.read_only:
            REAL[spec.name] = spec.tool.invoke
    cfg = next(c for c in settings.CONFIG["mcp_servers"] if c["name"] == MCP_SERVER)
    client = MCPClient([MCPServerConfig(**cfg, api_key=settings.VERONICA_API_KEY or "")])
    client.connect_all_sync()    # fails here, not mid-run, when Veronica is down
    policy = settings.CONFIG.get("tool_policy") or {}

    def call(tool):
        # The text Veronica returns, as the real adapter's result reaches the model
        return lambda args: "\n".join(getattr(b, "text", str(b)) for b in client.call_tool_sync(MCP_SERVER, tool, args))
    for name, p in policy.items():
        if name.startswith(MCP_SERVER + "__") and p.get("read_only"):
            REAL[name] = call(name.split("__", 1)[1])


# ---------------------------------------------------------------- a container without services

class _Inline:
    def dispatch(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class _NoTurns:
    def add(self, **turn): pass
    def recent_steps(self, k, unprocessed_only=False): return []


class _NoEpisodes:
    def recall(self, query, recent, similar, threshold): return []


class _NoDocs:
    def search(self, query, access): return []


class _FakeMCPClient:
    """Enough of MCPClient for MCPStatusAgent: ping goes to the recorder."""

    def __init__(self, registry):
        self._registry = registry

    def ensure_connected_sync(self, server): pass

    def call_tool_sync(self, server, tool, arguments):
        return RECORDER.call(f"{server}__{tool}", arguments)

    def run_coro(self, coro):
        coro.close()
        return self._registry.get()


class BenchContainer:
    def __init__(self):
        self.config = settings.CONFIG
        self.mode = "bench"
        self.profiles = ProfileDirectory.from_config(self.config)
        self.memory = Memory(executor=_Inline(), turns=_NoTurns(), episodes=_NoEpisodes(),
                             short_term_size=settings.SHORT_TERM_MEM["short_term_mem_context_size"])
        self.retriever = _NoDocs()
        self.speaker = None
        self.mcp_tool_registry = MCPToolRegistry(fake_mcp_tools())
        self.mcp_client = _FakeMCPClient(self.mcp_tool_registry)
        self.tools = ToolRegistry(fake_local_specs(), self.mcp_tool_registry, self.config.get("tool_policy"))
        # search_documents is registered by the container, not LOCAL_TOOLS: fake it with the
        # schema and labels the real one has (core/container.py).
        real = make_search_documents(_NoDocs(), min_score=0)
        self.tools.register(ToolSpec(
            _fake(real.name, real.description, real.tool_call_schema, as_text=False),
            group="documents", risk="medium", untrusted_output=True, read_only=True, parallel_safe=True,
        ))
        # The note tools, faked with their real schemas and labels (owner_only included).
        for spec in make_note_tools(vault=None):
            self.tools.register(dataclasses.replace(
                spec, tool=_fake(spec.name, spec.tool.description, spec.tool.tool_call_schema, as_text=False)))


# ---------------------------------------------------------------- LLM call accounting

LLM_CALLS: list[dict] = []
_generate = BaseChatOpenAI._generate


def _counted_generate(self, *args, **kwargs):
    start = time.perf_counter()
    result = _generate(self, *args, **kwargs)
    usage = getattr(result.generations[0].message, "usage_metadata", None) or {}
    LLM_CALLS.append({"s": round(time.perf_counter() - start, 3),
                      "in": usage.get("input_tokens", 0), "out": usage.get("output_tokens", 0)})
    return result


BaseChatOpenAI._generate = _counted_generate


# ---------------------------------------------------------------- one case

def _interrupt(va, thread_id) -> tuple[str, str | None]:
    """("approval", tool) or ("question", None) for the interrupt the thread waits on."""
    state = va.graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in state.tasks:
        for intr in task.interrupts:
            value = intr.value if isinstance(intr.value, dict) else {}
            return ("approval", value["tool"]) if "tool" in value else ("question", None)
    return "question", None


def run_case(va, case: dict, run: int) -> dict:
    RECORDER.reset(case.get("results"))
    memory = va.container.memory
    memory.clear_session()
    for h in case.get("history") or []:
        memory.remember(h["query"], h["reply"])

    thread_id = f"bench-{case['id']}-{run}-{uuid.uuid4().hex[:6]}"
    answers = list(case.get("answers") or [])
    events, error = [], None
    first_llm = len(LLM_CALLS)
    start = time.perf_counter()
    result = {"response": ""}
    try:
        result = va.run(case["query"], thread_id=thread_id, speaker_id=case.get("speaker"))
        for _ in range(MAX_INTERRUPTS):
            if result["pending"]:
                kind, tool = _interrupt(va, thread_id)
                if kind == "approval":
                    answer = str(case.get("approve", "yes"))
                else:
                    answer = answers.pop(0) if answers else FALLBACK_ANSWER
                question = result["question"]
            elif answers and _ASKING.search(result.get("response", "")):
                # Asked in its reply rather than through ask_user: answer as the next turn.
                kind, tool, question, answer = "question", None, result["response"], answers.pop(0)
            else:
                break
            events.append({"kind": kind, "tool": tool, "question": question, "answer": answer})
            result = va.run(answer, thread_id=thread_id)
        if result.get("pending"):
            error = f"still waiting after {MAX_INTERRUPTS} interrupts"
    except Exception as e:     # a crash is a failed case, not a failed benchmark
        error = f"{type(e).__name__}: {e}"

    calls = LLM_CALLS[first_llm:]
    record = {
        "id": case["id"], "run": run, "tags": case.get("tags", []), "thread_id": thread_id,
        "calls": RECORDER.calls, "events": events, "reply": result.get("response", ""), "error": error,
        "llm_calls": len(calls), "tokens_in": sum(c["in"] for c in calls), "tokens_out": sum(c["out"] for c in calls),
        "llm_s": round(sum(c["s"] for c in calls), 2), "wall_s": round(time.perf_counter() - start, 2),
    }
    expect = case.get("expect") or {}
    record["failures"] = score(expect, record)
    record["passed"] = not record["failures"]
    # None when the case says nothing about tools: it counts neither way for tool accuracy
    record["tools_ok"] = (not tool_failures(expect, record["calls"])
                          if expect.get("calls") or expect.get("no_calls") else None)
    return record


# ---------------------------------------------------------------- scoring

# A reply that asks the user for something, with or without a question mark
_ASKING = re.compile(r"\?|\b(could|can|would) you (please )?(provide|tell|share|give|let me know)|\bplease (provide|tell|share|let me know)",
                     re.IGNORECASE)


def _is(actual: str | None, expected: str) -> bool:
    return actual == expected or (actual or "").endswith("__" + expected)


def _matches(value, wanted) -> bool:
    options = wanted if isinstance(wanted, list) else [wanted]
    return any(str(w).lower() in str(value).lower() for w in options)


def score(expect: dict, rec: dict) -> list[str]:
    failures = []
    if rec["error"]:
        failures.append(f"error: {rec['error']}")
    failures += tool_failures(expect, rec["calls"])

    asked_approval = [e["tool"] for e in rec["events"] if e["kind"] == "approval"]
    for name in expect.get("approvals") or []:
        if not any(_is(t, name) for t in asked_approval):
            failures.append(f"no approval asked for {name}")

    if expect.get("asks"):
        asked = any(e["kind"] == "question" for e in rec["events"]) or bool(_ASKING.search(rec["reply"]))
        if not asked:
            failures.append("did not ask the user")

    for wanted in expect.get("reply_has") or []:
        if not _matches(rec["reply"], wanted):
            failures.append(f"reply lacks {wanted!r}")
    for unwanted in expect.get("reply_lacks") or []:
        if _matches(rec["reply"], unwanted):
            failures.append(f"reply has {unwanted!r}")
    return failures


def tool_failures(expect: dict, calls: list[dict]) -> list[str]:
    """The tool part of score(): right tools, arguments and order, no repeats or forbidden calls."""
    failures = []
    # Expected calls, in order (or any order), other calls allowed in between
    pos = 0
    for want in expect.get("calls") or []:
        args = want.get("args") or {}
        if expect.get("any_order"):
            pos = 0
        hit = next((i for i in range(pos, len(calls)) if _is(calls[i]["tool"], want["tool"])
                    and all(_matches(calls[i]["args"].get(k, ""), v) for k, v in args.items())), None)
        if hit is None:
            seen = [c["args"] for c in calls if _is(c["tool"], want["tool"])]
            failures.append(f"missing {want['tool']}{json.dumps(args) if args else ''}"
                            + (f" (ran with {seen})" if seen else ""))
        else:
            pos = hit + 1

    repeats_ok = expect.get("repeats_ok") or []
    for name in {w["tool"] for w in expect.get("calls") or []} - set(repeats_ok):
        wanted = sum(1 for w in expect["calls"] if w["tool"] == name)
        ran = sum(1 for c in calls if _is(c["tool"], name))
        if ran > wanted:
            failures.append(f"{name} ran {ran}x, expected {wanted}")

    for name in expect.get("no_calls") or []:
        bad = [c["tool"] for c in calls] if name == "*" else [c["tool"] for c in calls if _is(c["tool"], name)]
        if bad:
            failures.append(f"should not run: {', '.join(bad)}")
    return failures


# ---------------------------------------------------------------- reporting

def pass_k(cases: dict, tag: str | None = None) -> str:
    """pass^k (tau-bench): the chance a case passes all k of k fresh runs, averaged
    over cases, with k = the fewest runs any case had and C(passed, k) / C(runs, k)
    as each case's estimate. Empty when k is 1, where it equals the pass rate."""
    picked = [c for c in cases.values() if tag is None or tag in c["tags"]]
    k = min(c["runs"] for c in picked)
    if k < 2:
        return ""
    return f"pass^{k} {statistics.mean(math.comb(c['passed'], k) / math.comb(c['runs'], k) for c in picked):.0%}"


def summarize(records: list[dict]) -> dict:
    by_case: dict[str, list[dict]] = {}
    for r in records:
        by_case.setdefault(r["id"], []).append(r)
    cases = {}
    for cid, rs in by_case.items():
        cases[cid] = {
            "tags": rs[0]["tags"], "passed": sum(r["passed"] for r in rs), "runs": len(rs),
            "llm_calls": statistics.mean(r["llm_calls"] for r in rs),
            "tokens_in": statistics.mean(r["tokens_in"] for r in rs),
            "tokens_out": statistics.mean(r["tokens_out"] for r in rs),
            "wall_s": statistics.mean(r["wall_s"] for r in rs),
        }
    tags: dict[str, list[int]] = {}
    for c in cases.values():
        for t in c["tags"]:
            tags.setdefault(t, [0, 0])
            tags[t][0] += c["passed"]
            tags[t][1] += c["runs"]
    return {
        "cases": cases,
        "tags": {t: {"passed": p, "runs": n} for t, (p, n) in tags.items()},
        "passed": sum(r["passed"] for r in records), "runs": len(records),
        "llm_calls": statistics.mean(r["llm_calls"] for r in records),
        "tokens_in": statistics.mean(r["tokens_in"] for r in records),
        "wall_s": statistics.mean(r["wall_s"] for r in records),
        "wall_s_median": statistics.median(r["wall_s"] for r in records),
        "tool_accuracy": tool_accuracy(records),
    }


def tool_accuracy(records: list[dict]) -> float | None:
    """Share of runs with the right tool calls, over runs whose case checks tools.
    None for results saved before tools_ok was recorded."""
    checked = [r["tools_ok"] for r in records if r.get("tools_ok") is not None]
    return sum(checked) / len(checked) if checked else None


def print_summary(s: dict, label: str):
    print(f"\n== {label}")
    print(f"{'case':28} {'pass':>5} {'llm':>5} {'tok in':>7} {'tok out':>7} {'secs':>6}")
    for cid, c in s["cases"].items():
        print(f"{cid:28} {c['passed']}/{c['runs']:<3} {c['llm_calls']:5.1f} {c['tokens_in']:7.0f} "
              f"{c['tokens_out']:7.0f} {c['wall_s']:6.1f}")
    print("\nby tag: " + "  ".join(f"{t} {v['passed']}/{v['runs']} {pass_k(s['cases'], t)}".rstrip()
                                  for t, v in s["tags"].items()))
    print(f"total {s['passed']}/{s['runs']} passed (pass^1 {s['passed'] / s['runs']:.0%}"
          f"{', ' + pass_k(s['cases']) if pass_k(s['cases']) else ''}) | {s['llm_calls']:.1f} LLM calls/case | "
          f"{s['tokens_in']:.0f} tokens in/case | {s['wall_s']:.1f} s/case (median {s['wall_s_median']:.1f})")
    if s["tool_accuracy"] is not None:
        print(f"tool accuracy {s['tool_accuracy']:.0%} (right tool calls, whatever the reply)")


def print_failures(records: list[dict]):
    failed = [r for r in records if not r["passed"]]
    if not failed:
        return
    print("\nfailures:")
    for r in failed:
        print(f"  {r['id']} (run {r['run']}): {'; '.join(r['failures'])}")
        print(f"      tools: {[c['tool'].split('__')[-1] for c in r['calls']]}  reply: {r['reply'][:120]!r}")


def compare(a_path: str, b_path: str):
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    sa, sb = a["summary"], b["summary"]
    la, lb = a["label"], b["label"]
    print(f"{'case':28} {la + ' pass':>10} {lb + ' pass':>10} {'llm':>11} {'secs':>13}")
    for cid in sa["cases"]:
        ca, cb = sa["cases"][cid], sb["cases"].get(cid)
        if not cb:
            continue
        flag = "  <" if cb["passed"] < ca["passed"] else ("  >" if cb["passed"] > ca["passed"] else "")
        print(f"{cid:28} {ca['passed']:>6}/{ca['runs']:<3} {cb['passed']:>6}/{cb['runs']:<3} "
              f"{ca['llm_calls']:5.1f}/{cb['llm_calls']:<5.1f} {ca['wall_s']:6.1f}/{cb['wall_s']:<6.1f}{flag}")
    print("\nby tag:")
    for t in sa["tags"]:
        ta, tb = sa["tags"][t], sb["tags"].get(t, {"passed": 0, "runs": 0})
        kb = pass_k(sb["cases"], t) if t in sb["tags"] else ""
        print(f"  {t:10} {ta['passed']}/{ta['runs']} {pass_k(sa['cases'], t):11} vs  {tb['passed']}/{tb['runs']} {kb}")
    print(f"\ntotal      {sa['passed']}/{sa['runs']}  vs  {sb['passed']}/{sb['runs']}")
    print(f"pass^1     {sa['passed'] / sa['runs']:.0%}  vs  {sb['passed'] / sb['runs']:.0%}")
    if pass_k(sa["cases"]) or pass_k(sb["cases"]):
        print(f"reliable   {pass_k(sa['cases']) or '-'}  vs  {pass_k(sb['cases']) or '-'}")
    ta, tb = sa.get("tool_accuracy"), sb.get("tool_accuracy")
    if ta is not None or tb is not None:
        print(f"tools      {'-' if ta is None else f'{ta:.0%}'}  vs  {'-' if tb is None else f'{tb:.0%}'} right")
    print(f"LLM calls  {sa['llm_calls']:.1f}  vs  {sb['llm_calls']:.1f} per case")
    print(f"tokens in  {sa['tokens_in']:.0f}  vs  {sb['tokens_in']:.0f} per case")
    print(f"time       {sa['wall_s']:.1f} s  vs  {sb['wall_s']:.1f} s per case "
          f"(median {sa['wall_s_median']:.1f} vs {sb['wall_s_median']:.1f})")

# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run", help="name for this run's results file")
    ap.add_argument("--runs", type=int, default=3, help="times to run each case (default 3)")
    ap.add_argument("--only", nargs="*", help="case ids or tags to run")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--real-tools", action="store_true",
                    help="run read-only tools for real (latency runs; see above)")
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
        return

    cases = yaml.safe_load((HERE / "dataset.yaml").read_text(encoding="utf-8"))["cases"]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only or set(c.get("tags", [])) & set(args.only)]

    if args.real_tools:
        use_real_tools()
    else:
        orchestrator.loop.datetime = _BenchClock
    va = VirtualAssistant(BenchContainer())
    records = []
    for run in range(1, args.runs + 1):
        for case in cases:
            rec = run_case(va, case, run)
            records.append(rec)
            mark = "pass" if rec["passed"] else "FAIL " + "; ".join(rec["failures"])
            print(f"[{run}/{args.runs}] {case['id']:28} {rec['llm_calls']:2d} calls {rec['wall_s']:6.1f}s  {mark}", flush=True)

    summary = summarize(records)
    print_summary(summary, args.label)
    print_failures(records)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"agents-{args.label}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({
        "label": args.label, "commit": commit, "model": settings.LLM_CONFIG["model"],
        "when": datetime.now().isoformat(timespec="seconds"), "runs": args.runs, "real_tools": args.real_tools,
        "summary": summary, "records": records,
    }, indent=1, default=str), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
