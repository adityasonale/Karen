"""
Routing benchmark: does a prompt layout keep Karen's routing right, and where
does a turn's time go?

Runs the labelled turns in evaluation/routing_dataset.yaml through Karen's
plain LLM calls, in Karen's order (router → supervisor or conversation →
memory extraction), against the real model. Records per call:

  - correctness: router route, supervisor agent plan, memory-extraction facts
  - llama-server's timings: tokens read fresh (prompt_n), tokens reused from
    the cache (cache_n), prompt time, generated tokens, generation time

The prompts come from the checkout in the CURRENT DIRECTORY, so one copy of
this script compares two layouts. Run it from each repo root:

    cd ~/projects/Karen                 # main: old layout
    python ../Karen-prompt-layout/evaluation/bench_routing.py --label main
    cd ~/projects/Karen-prompt-layout   # branch: new layout
    python evaluation/bench_routing.py --label branch
    python evaluation/bench_routing.py --compare evaluation/results/main-*.json evaluation/results/branch-*.json

Results are saved next to this script, in evaluation/results/ (gitignored).

Restart llama-server before each run so both start with a cold cache (the
first turn is reported separately anyway). By default requests go through
llm-server (config.yaml llm.base_url + LLM_SERVER_API_KEY), like Karen's own.
--base-url http://127.0.0.1:<port>/v1 talks to a llama-server directly.

What it leaves out: the ReAct agents' own calls (their prompts are the same in
both layouts), document RAG content, and long-term memory recall. Memory is
the dataset's scripted history, so every run sees the same inputs whatever
the model answers.
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.getcwd())   # the checkout under test, not this file's repo

import httpx
import yaml

from core.capabilities import CapabilityCatalog
from llm.prompts import KarenPrompts
from memory.formatting import recall_block, recent_for_routing
from memory.short_term import Exchange
from orchestrator.agents.registry import supervisor_agent_list
from orchestrator.agents.supervisor import SupervisorAgent
from settings import LLM_CONFIG, LLM_SERVER_API_KEY
from utils import strip_code_fences

HERE = Path(__file__).resolve().parent
DATASET = HERE / "routing_dataset.yaml"
RESULTS = HERE / "results"
OWNER = {"id": "bench", "name": "Aditya", "relationship": "owner"}
SHORT_TERM_SIZE = 3   # config.yaml short_term_mem_context_size

# Veronica's tools as Karen sees them live: (namespaced name, description).
# Feeds CapabilityCatalog, so the router's capabilities and the persona's
# Known Systems are rendered by Karen's own code.
VERONICA_TOOLS = [
    ("veronica__ping", "Check that Veronica is up and responding."),
    ("veronica__read_emails", "Search and read emails from the owner's Gmail inbox."),
    ("veronica__send_email", "Send an email from the owner's Gmail account."),
    ("veronica__search_track", "Search Spotify for a track, album or playlist."),
    ("veronica__play", "Start or resume playback on Spotify."),
    ("veronica__pause", "Pause Spotify playback."),
    ("veronica__next_track", "Skip to the next track."),
    ("veronica__add_to_queue", "Add a track to the playback queue."),
    ("veronica__now_playing", "Report the track currently playing."),
]


class _Tool:
    def __init__(self, name, description):
        self.name, self.description = name, description


class _Registry:
    def get(self):
        return [_Tool(n, d) for n, d in VERONICA_TOOLS]


# ---------------------------------------------------------------- LLM calls

class _NoProfile:
    """A checkout from before prompt profiles (llm/prompts/profiles/): plain
    system + user messages, enable_thinking always sent, as llm/client.py did."""
    name = "none (pre-profile checkout)"

    def messages(self, role, system, user):
        return [("system", system), ("user", user)]

    def request_extras(self, role, thinking):
        return {"chat_template_kwargs": {"enable_thinking": thinking}}


def load_profile(name: str | None):
    try:
        from llm.prompts.profiles import get_profile
    except ImportError:
        if name:
            sys.exit(f"--profile {name}: this checkout has no llm/prompts/profiles/")
        return _NoProfile()
    return get_profile(name or LLM_CONFIG.get("prompt_profile"))


class Client:
    def __init__(self, base_url: str, api_key: str, model: str, profile):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.profile = profile
        self.thinking = LLM_CONFIG.get("thinking") or {}
        self.http = httpx.Client(timeout=LLM_CONFIG.get("timeout", 300))

    def call(self, role: str, system: str, user: str) -> dict:
        """One call, as llm/completions.py would make it. Returns text + timings."""
        enable = bool(self.thinking.get(role, self.thinking.get("default", False)))
        body = {
            "model": self.model,
            "messages": [{"role": r, "content": c} for r, c in self.profile.messages(role, system, user)],
            "temperature": LLM_CONFIG.get("temperature", 0),
            **self.profile.request_extras(role, enable),
        }
        start = time.perf_counter()
        r = self.http.post(self.url, json=body, headers=self.headers)
        wall = time.perf_counter() - start
        r.raise_for_status()
        out = r.json()
        t = out.get("timings") or {}
        return {
            "role": role,
            "text": out["choices"][0]["message"].get("content") or "",
            "prompt_n": t.get("prompt_n"),          # tokens read fresh
            "cache_n": t.get("cache_n"),            # tokens reused from the cache
            "prompt_ms": t.get("prompt_ms"),
            "predicted_n": t.get("predicted_n"),
            "predicted_ms": t.get("predicted_ms"),
            "wall_s": round(wall, 3),
        }


# ---------------------------------------------------------------- one run

def run_once(client: Client, turns: list[dict]) -> list[dict]:
    prompts = KarenPrompts()
    catalog = CapabilityCatalog(_Registry(), ["veronica"])
    capabilities, known_systems = catalog.action_capabilities(), catalog.known_systems()
    agents = supervisor_agent_list()
    identity = prompts.identity(OWNER)
    parser = SupervisorAgent(memory=None)
    history: list[Exchange] = []
    records = []

    for i, turn in enumerate(turns):
        q = turn["query"]
        calls, rec = [], {"turn": i, "query": q, "expected_route": turn["route"]}

        c = client.call("router", *prompts.router(q, recent_for_routing(history[-1:]), capabilities))
        calls.append(c)
        route = c["text"].strip().lower()
        rec["route"] = route if route in ("conversation", "action") else f"invalid:{route[:30]}"
        rec["route_ok"] = rec["route"] == turn["route"]

        # Like Karen: the router's answer decides what runs next.
        if rec["route"] == "action":
            c = client.call("supervisor", *prompts.supervisor(q, agents, recent_for_routing(history[-3:])))
            calls.append(c)
            try:
                json.loads(strip_code_fences(c["text"]))
                rec["plan_json_ok"] = True
            except ValueError:
                rec["plan_json_ok"] = False
            rec["agents"] = [step["agent"] for step in parser._parse_plan(c["text"], q)]
        else:
            memory = recall_block(history[-SHORT_TERM_SIZE:], [])
            calls.append(client.call("conversation", *prompts.conversation(q, memory, known_systems, identity)))
        if turn["route"] == "action":
            rec["expected_agents"] = turn["agents"]
            rec["agents_ok"] = rec.get("agents") == turn["agents"]

        c = client.call("memory_extraction", *prompts.memory_extraction(q, turn["reply"]))
        calls.append(c)
        try:
            facts = json.loads(strip_code_fences(c["text"]) or "[]")
            rec["facts_json_ok"] = isinstance(facts, list)
            rec["facts"] = facts if isinstance(facts, list) else []
        except ValueError:
            rec["facts_json_ok"], rec["facts"] = False, []
        if "facts" in turn:
            rec["facts_ok"] = bool(rec["facts"]) == turn["facts"]

        rec["calls"] = calls
        records.append(rec)
        history.append(Exchange(query=q, response=turn["reply"]))

        mark = lambda ok: "ok " if ok else ("-- " if ok is None else "XX ")
        print(f"  [{i:2}] route {mark(rec['route_ok'])} agents {mark(rec.get('agents_ok'))}"
              f"facts {mark(rec.get('facts_ok'))} {sum(x['wall_s'] for x in calls):5.2f}s  {q[:50]}")
    return records


# ---------------------------------------------------------------- summary

def _rate(records, key):
    vals = [r[key] for r in records if key in r]
    return {"correct": sum(vals), "total": len(vals)}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 1) if xs else None


def summarize(runs: list[list[dict]]) -> dict:
    records = [r for run in runs for r in run]
    # Only the very first turn starts cold; after it every system prompt has been seen.
    warm = records[1:]
    summary = {key: _rate(records, key) for key in
               ("route_ok", "agents_ok", "plan_json_ok", "facts_ok", "facts_json_ok")}

    per_role = {}
    for role in ("router", "supervisor", "conversation", "memory_extraction"):
        calls = [c for r in warm for c in r["calls"] if c["role"] == role]
        if not calls:
            continue
        per_role[role] = {
            "calls": len(calls),
            "prompt_n": _mean(c["prompt_n"] for c in calls),
            "cache_n": _mean(c["cache_n"] for c in calls),
            "prompt_ms": _mean(c["prompt_ms"] for c in calls),
            "predicted_n": _mean(c["predicted_n"] for c in calls),
            "predicted_ms": _mean(c["predicted_ms"] for c in calls),
            "wall_ms": _mean(c["wall_s"] * 1000 for c in calls),
        }
    summary["per_role_warm"] = per_role

    # Time to reply = everything before the answer; extraction runs after it, in the background.
    reply = [sum(c["wall_s"] for c in r["calls"] if c["role"] != "memory_extraction") for r in warm]
    summary["reply_s_median_warm"] = round(statistics.median(reply), 2) if reply else None
    summary["turn_s_median_warm"] = round(statistics.median(
        sum(c["wall_s"] for c in r["calls"]) for r in warm), 2) if warm else None
    summary["cold_first_turn_s"] = round(sum(c["wall_s"] for c in records[0]["calls"]), 2)
    summary["timings_present"] = all(c["prompt_n"] is not None for r in records for c in r["calls"])
    return summary


def print_summary(label: str, s: dict) -> None:
    print(f"\n=== {label}")
    for key in ("route_ok", "agents_ok", "plan_json_ok", "facts_ok", "facts_json_ok"):
        print(f"  {key:14} {s[key]['correct']}/{s[key]['total']}")
    print(f"  {'role':18} {'fresh':>6} {'cached':>6} {'prompt':>8} {'gen tok':>7} {'gen':>8} {'wall':>8}")
    for role, r in s["per_role_warm"].items():
        print(f"  {role:18} {r['prompt_n']!s:>6} {r['cache_n']!s:>6} {r['prompt_ms']!s:>6}ms "
              f"{r['predicted_n']!s:>7} {r['predicted_ms']!s:>6}ms {r['wall_ms']!s:>6}ms")
    print(f"  time to reply (median, warm): {s['reply_s_median_warm']}s   "
          f"whole turn incl. extraction: {s['turn_s_median_warm']}s   cold first turn: {s['cold_first_turn_s']}")
    if not s["timings_present"]:
        print("  WARNING: no llama-server timings in the responses — cache numbers are missing")


def compare(paths: list[str]) -> None:
    for path in paths:
        data = json.loads(Path(path).read_text())
        print_summary(f"{data['label']}  ({Path(path).name})", data["summary"])
    a, b = (json.loads(Path(p).read_text()) for p in paths[:2])
    ra = {(r["turn"]): r for r in a["runs"][0]}
    rb = {(r["turn"]): r for r in b["runs"][0]}
    diffs = [(t, ra[t], rb[t]) for t in ra if t in rb and
             (ra[t]["route"], ra[t].get("agents")) != (rb[t]["route"], rb[t].get("agents"))]
    print(f"\n=== turns routed differently ({a['label']} vs {b['label']}, run 1)")
    for t, x, y in diffs:
        print(f"  [{t:2}] {x['query'][:50]:50} {x['route']} {x.get('agents', '')}  |  {y['route']} {y.get('agents', '')}")
    if not diffs:
        print("  none")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", help="name for this run, e.g. main or branch")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--base-url", default=LLM_CONFIG["base_url"])
    ap.add_argument("--api-key", default=LLM_SERVER_API_KEY)
    ap.add_argument("--model", default=LLM_CONFIG["model"])
    ap.add_argument("--profile", help="prompt profile to use (default: config.yaml llm.prompt_profile)")
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--compare", nargs="+", metavar="RESULT_JSON")
    args = ap.parse_args()

    if args.compare:
        return compare(args.compare)
    if not args.label:
        ap.error("--label is required for a run")

    turns = yaml.safe_load(Path(args.dataset).read_text())["turns"]
    profile = load_profile(args.profile)
    client = Client(args.base_url, args.api_key, args.model, profile)
    print(f"{args.label}: {len(turns)} turns × {args.runs} runs, prompts from {os.getcwd()}, "
          f"profile {profile.name}, {client.url}")

    runs = []
    for n in range(args.runs):
        print(f" run {n + 1}/{args.runs}")
        runs.append(run_once(client, turns))

    summary = summarize(runs)
    print_summary(args.label, summary)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.label}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"label": args.label, "cwd": os.getcwd(), "model": args.model,
                               "profile": profile.name, "summary": summary, "runs": runs}, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
