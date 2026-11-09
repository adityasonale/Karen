# Karen — Backlog

Open work, in three lists: fixes for things that are wrong, new features, and upgrades to systems
that already work. Background: the ecosystem site (`~/projects/ecosystem`) and
`docs/history.md`. When an item is done, delete it here and record it in `docs/history.md`.

---

## Pending fixes

- **Multi-turn reminder routing.** Short follow-ups ("10 pm") may not route back to the reminder
  agent. Fix: `can_ask = True` on `ReminderAgent` plus its prompt; the `ask_user` mechanics and
  CLI interrupt handling already exist.
- **Interrupt hijack.** An unrelated message on a paused Discord/API thread is consumed as the
  interrupt answer (a confirm reads it as a decline: safe but surprising). Needs an escape hatch:
  "cancel", or a timeout.
- **Veronica offline at startup.** Email and music bind no tools and rely on the prompt to say
  "not connected", which isn't a guarantee. Per-agent health checks were rejected; design a
  routing-level or generic tool-availability check.
- **"What did I last ask?" uses old memories.** The conversation prompt mixes the last 3 exchanges
  with episodic hits; Qwen-9B answered from an old "send an email" episode, not the latest
  request. Context-engineering fix: label recent exchanges as ordered (most recent last) and say
  recency questions use only those; check with `evaluation/bench_routing.py`.
- **Terminal agent on Windows.** `terminal.roots` (`~/projects`) doesn't exist on the laptop (needs
  `D:/Projects` in `config.local.yaml`), and only `git` is available there; the model is still
  offered all 11 commands. Show only `available_commands()`, or implement ls/find/du/head/wc/grep
  in Python so they work on both machines.
- **Duplicate Celery tasks** after a restart before a reminder fires. Harmless (`is_done` check).
  Fix: store `celery_task_id` on the reminder (needs Alembic first, see Upgrades).
- **Step 28 prompt fixes are unverified.** The memory-extraction examples and the news-routing rule
  were changed but not benchmarked. Rerun `evaluation/bench_routing.py` (restart llama-server
  first; a one-turn difference is noise) and compare with the Step 28 baseline, 3 runs: 45/48
  routes, 30/33 plans, 36/42 facts, 0.98 s to reply.
- **Benchmark gap.** No turn mixes a command with a personal fact ("remind me, my sister's flight
  lands at 6"), which the new extraction rule could wrongly skip. Add one to `routing_dataset.yaml`.
- **Missed fact.** "I'm building a voice assistant called Karen" yields no fact in either prompt
  layout (the reply is "That's me!").
- **Terminal agent in Docker.** `~/projects` doesn't exist in the container, so every command is
  refused there until `terminal.roots` points at a mounted folder.
- **Ecosystem pages** (separate `ecosystem` repo): footers still cite the Step 28 branch; point
  them at `main`.
- **Dead code to remove (needs a go-ahead):** `GraphState.reminder` (`orchestrator/state.py`),
  an unused legacy field.
- **ragas shim.** Remove `evaluation/__init__.py`'s `ChatVertexAI` stub once ragas stops importing
  `langchain_community.chat_models.vertexai`.

## New features

- **Production checkpointer.** Replace `InMemorySaver` with a Redis-backed saver (Redis already
  runs for Celery). Today a restart, including every deploy, drops in-flight interrupts and
  ReAct loops.
- **API-mode reminder notifications.** Webhook delivery (online → TTS and chat → Discord exist).
- **Speaker identification.** Voice recognition next to `Listen()` (enrolled voices → id, confidence
  threshold); Discord user ids and API keys → ids; per-user memory (`memory.for_user(id)`); owner
  confirmation for outward actions even when the voice matched. The `PERMISSIONS` rows for
  family and guest only take effect once interfaces pass real speaker ids.
- **Local Whisper STT** to replace Google SpeechRecognition (Groq Whisper was removed in Step 19).
- **Terminal agent phase 2.** Separate high-risk tools that need approval: run tests, start/stop
  services.
- **Continuous inbox monitoring.** A background poller plus cache, not a graph node.
- **Single agent loop** (agreed target). Reads every tool and its labels from `ToolRegistry`; its
  policy node is `gate_node`'s logic; `ToolSpec.group` picks tools per turn.
- **llm-server** (separate repo): log prompt tokens, cached tokens and prompt time per call,
  tagged by kind of call; translate a generic thinking on/off into each model's own flag in
  `models.yaml`, so Karen stays model-agnostic.
- **Query rewriting** for RAG. Deferred: adds latency, low benefit for direct personal queries.

## Upgrades to existing systems

- **Alembic migrations.** Today a schema change means deleting `data/karen.db`.
- **Latency.** ~1 s from query to reply on Qwen3.5-9B (RTX 4060, Vulkan). Levers: merge the router
  into the supervisor (one fewer call), shorter prompts, an official llama.cpp CUDA build instead
  of Docker's Vulkan one, and memory extraction competing with the next turn for the model.
- **Prompt profiles for ReAct agents.** Their prompts don't get profile reminders yet, because
  their message lists grow over the tool loop.
- **Deploy time.** ~30 min because the VM rebuilds the image. Fix: build in CI, push to GCR, and
  have the VM pull it.
- **Reminder scheduling.** The old notes say reminders still lean on the threading fallback
  scheduler and should move fully to Celery ETA. Check how they run today before acting on it.
- **`datasets` pin.** Pinned to 2.20.0 because the process crashed after the ragas upgrade brought
  in 5.x (cause not confirmed). Find the real cause before unpinning.
