# Karen — Backlog

Open work, in three lists: fixes for things that are wrong, new features, and upgrades to systems
that already work. Background: the ecosystem site (`~/projects/ecosystem`) and
`docs/history.md`. When an item is done, delete it here and record it in `docs/history.md`.

---

## Pending fixes

- **Interrupt hijack.** An unrelated message on a paused Discord/API thread is consumed as the
  interrupt answer (a confirm reads it as a decline: safe but surprising). Needs an escape hatch:
  "cancel", or a timeout.
- **Veronica offline at startup.** The loop then binds no email or music tools and relies on the
  known-systems block to say "not connected", which isn't a guarantee. Per-agent health checks
  were rejected; design a generic tool-availability check.
- **Terminal agent on Windows.** `terminal.roots` (`~/projects`) doesn't exist on the laptop (needs
  `D:/Projects` in `config.local.yaml`), and only `git` is available there; the model is still
  offered all 11 commands. Show only `available_commands()`, or implement ls/find/du/head/wc/grep
  in Python so they work on both machines.
- **Duplicate Celery tasks** after a restart before a reminder fires. Harmless (`is_done` check).
  Fix: store `celery_task_id` on the reminder (the column exists; nothing writes it yet).
- **Terminal agent in Docker.** `~/projects` doesn't exist in the container, so every command is
  refused there until `terminal.roots` points at a mounted folder.
- **Ecosystem pages** (separate `ecosystem` repo): footers still cite the Step 28 branch; point
  them at `main`.
- **ragas shim.** Remove `evaluation/__init__.py`'s `ChatVertexAI` stub once ragas stops importing
  `langchain_community.chat_models.vertexai`.
- **Email loses the draft on an edit request** (seen with the old email agent; recheck on the loop). At the send confirmation, "add a few things
  from your side" is read as a decline (`cancelled`), and the draft isn't kept, so the next turn's
  email step says it can't see one. On "create the draft again" the recipient became "your owner"
  instead of the address used earlier. Only re-typing the whole request worked (2026-11-13 log,
  turns 13–19). Related to the interrupt hijack above.

## New features

- **Episodic memory, read path verified live.** The conversation prompt now gets the 5 latest
  episodes plus the steps of turns not built yet, but no run against Qwen3.5-9B yet. Replay the 2026-11-10 transcript ("what was the last
  thing I asked you to do?", "and then?") and check the answers. Still open: topic search
  ("did my email to Aditya go?", e.g. SQLite FTS5).
- **Episodic memory, scope.** Every action step is recorded, read-only ones (time, battery) too;
  the read path decides what to show. Filtering by `speaker_id` for family and guests is not done.
- **Episode builder, prompt checked on Qwen3.5-9B.** `python scripts.py build-episodes --dry-run`
  over real turns; check grouping (a retry joins its task), skips, and that failures are reported.
  Check live that the gap rule keeps a back-and-forth in one episode, that importance varies now
  the example no longer says 0.5, and that `people` lists a message's recipient.
- **Recall scoring, the rest.** Recall is the latest 3 episodes plus up to 3 older ones by cosine
  similarity (>= 0.3, calibrated on 4 episodes and 6 questions; retune on more). Still open from the
  article: weigh in importance and access count (adds `access_count`, `last_accessed`). Importance is
  0.5 on every episode so far (the model doesn't vary it); set it in code from the tools used, or
  drop it, before it gets a weight.
- **Episode compression.** From the article: summarise or merge old, rarely recalled, low-importance
  episodes (after 30 days). Also open: a lesson field, and lessons feeding procedural memory.
- **Semantic memory, checked live.** `python scripts.py extract-facts --dry-run` over real turns on
  Qwen3.5-9B: does it skip requests and Karen's claims, update instead of duplicating, and cite the
  right turns? Recall's 0.3 threshold was set on six made-up facts; retune on real ones.
- **Semantic memory, the rest.** Facts carry the speaker (also in the Qdrant payload) but recall
  doesn't filter by it yet (needs speaker identification). No way to correct a fact by hand except
  saying so to Karen.
- **Procedural memory.** Doesn't exist yet. Preferences said in conversation ("sign my emails as
  Aditya") become rules injected into the loop's prompt. Could be a second extractor like the
  fact one; the fact prompt already tells the model to leave preferences out.
- **Production checkpointer.** Replace `InMemorySaver` with a Redis-backed saver (Redis already
  runs for Celery). Today a restart, including every deploy, drops in-flight interrupts and
  ReAct loops.
- **Speaker identification.** Voice recognition next to `Listen()` (enrolled voices → id, confidence
  threshold); Discord user ids and API keys → ids; per-user memory (`memory.for_user(id)`); owner
  confirmation for outward actions even when the voice matched. The `PERMISSIONS` rows for
  family and guest only take effect once interfaces pass real speaker ids.
- **Local Whisper STT** to replace Google SpeechRecognition (Groq Whisper was removed in Step 19).
- **Terminal agent phase 2.** Separate high-risk tools that need approval: run tests, start/stop
  services.
- **Continuous inbox monitoring.** A background poller plus cache, not a graph node.
- **System monitoring on a schedule.** The CPU/memory/network/battery/process tasks in
  `background_worker/tasks.py` were never run (beat wasn't started) and were taken off the beat
  schedule when beat came on for episodes: they return `HealthIssue` dataclasses the JSON result
  serializer can't encode, and nothing acts on an issue. Make them JSON-safe and notify, then reschedule.
- **Single agent loop, what's left.** The agent benchmark (`evaluation/agent_bench/run.py`, 27
  cases, fake tools) exists, but its `dataset.yaml` and `veronica_tools.json` aren't committed yet.
  Add document questions (does the model call `search_documents`?), and get back to 78/81: the parallel-call
  split (benchmark it). Pick tools per turn by `ToolSpec.group` once
  there are too many.
- **Multi-part replies drop a question.** "What time is it? Also remind me in 2 hours": the
  reminder is set but the reply leaves out the time (bench `time_then_reminder`, 0/3). Two rule
  tweaks (answer every question) didn't help; try it after the next prompt or model change.
- **llm-server** (separate repo): log prompt tokens, cached tokens and prompt time per call,
  tagged by kind of call; translate a generic thinking on/off into each model's own flag in
  `models.yaml`, so Karen stays model-agnostic.
- **Personal knowledge (RAG + personal data).** Vault + SQLite as sources of truth, Qdrant as a
  derived index, note/todo/workout/finance tools. Step-by-step plan: `docs/rag-plan.md`.
- **Query rewriting** for RAG. Deferred: adds latency, low benefit for direct personal queries.

## Upgrades to existing systems
- **`localhost` on Windows.** It tries IPv6 first; a service bound only to `127.0.0.1` then costs
  2 s per new connection (Qdrant did: fixed in `config.yaml`). Check Redis (6380) and llm-server
  (8100) the same way while they're running; the gateway (4000) is fine.
- **Latency.** ~1 s from query to reply on Qwen3.5-9B (RTX 4060, Vulkan). Levers: shorter prompts
  (every loop call carries every tool definition), prefix caching, an official llama.cpp CUDA build instead
  of Docker's Vulkan one, and memory extraction competing with the next turn for the model.
- **Prompt profiles for the loop.** Its prompt doesn't get profile reminders yet, because its
  message list grows over the tool rounds.
- **Deploy time.** ~30 min because the VM rebuilds the image. Fix: build in CI, push to GCR, and
  have the VM pull it.
- **Reminder scheduling.** The old notes say reminders still lean on the threading fallback
  scheduler and should move fully to Celery ETA. Check how they run today before acting on it.
- **`datasets` pin.** Pinned to 2.20.0 because the process crashed after the ragas upgrade brought
  in 5.x (cause not confirmed). Find the real cause before unpinning.
