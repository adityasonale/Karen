# Karen — History

How Karen got its current shape, 2–3 lines per step. Current design: the ecosystem site
(`~/projects/ecosystem`).
Open work: `docs/backlog.md`.

- **Steps 1–4: graph and agents.** Stable LangGraph structure, nodes split into agent classes,
  a supervisor node, and tool use through ReAct loops.
- **Step 5: background reminders.** Celery + Redis schedule reminders at their due time;
  notifications by mode (online → TTS, chat → Discord); pending reminders rescheduled on startup.
- **Step 6: advanced RAG.** Hybrid search (BM25 + Qdrant, fused with RRF); document RAG moved from
  FAISS to Qdrant; cross-encoder reranking added.
- **Step 8: MCP client.** Karen connects to MCP servers (SSE/stdio); MCP tools become LangChain
  tools named `<server>__<tool>`. Veronica, a separate repo, serves Gmail and later Spotify.
- **Step 9: MCP status + email agent.** `MCPStatusAgent` and `EmailAgent` added. `MCPClient` got
  one persistent event loop: `asyncio.run()` per call had been killing the SSE session.
- **Step 10: central memory writes.** One `store_memory` node at the end of every branch saves
  every exchange; long-term writes run in the background; greetings skip long-term storage.
- **Step 11: human in the loop.** Approval gate before sending email; `ask_user` lets an agent ask
  a clarifying question by interrupt. Interrupted nodes re-run from the top on resume.
- **Step 12: cleanup.** `karen.db` moved to `data/`; the background MCP health poller was removed:
  status is pinged live when asked (clients shouldn't heartbeat every server).
- **Step 13: routing context + lazy reconnect.** The supervisor sees the last 3 exchanges, so
  follow-ups like "recheck it" route right; MCP reconnects on demand when Veronica starts late.
- **Step 14: music agent.** Spotify tools through Veronica with no approval step, since a wrong
  track is cheap to fix. Rule set: irreversible + outward-facing asks first; reversible acts.
- **Step 15: one entry point.** `VirtualAssistant.run()` handles invoke vs resume for every
  interface; CLI, Discord and API became thin adapters and got interrupts for free.
- **Step 16: shared ReAct plumbing.** Identical agent code moved into `AgentBase`.
- **Step 17: voice input.** `Listen()` became the CLI's input (`input_mode: voice | text`); the
  mic starts on speech, with no wake word.
- **Step 18: error resilience.** One bad query no longer ends the CLI session; the API stopped
  returning raw exception text (logged server-side instead).
- **Step 19: local models only.** Every LLM call goes to llm-server via `ChatOpenAI`; Groq,
  Karen's own LLM server and the coding agent were removed.
- **Step 20: agent registry.** Adding an agent went from six places to one,
  `agents/registry.py: ACTION_AGENTS`.
- **Step 21: live capabilities.** What Karen can do is built from the agents and live MCP tools;
  `SystemAgent` added (time, date, battery); speaking moved out of the graph into the CLI.
- **Step 22: memory package.** `memory/` with one `Memory` facade; agents no longer know about
  Qdrant payloads or prompt formatting. Stored data unchanged.
- **Step 23: speaker profiles.** Who is speaking comes from config profiles (owner, family,
  guest); no names hardcoded in personas. An unknown speaker is a guest.
- **Step 24: multi-step results fix.** Research reported outside `response`, which duplicated
  replies and hid the web-research warning on emails. Agents now report only via `response`.
- **Step 25: tool registry.** Every tool is described once with its group and labels; agents
  take tools by group. MCP arguments got their real types instead of `str`.
- **Step 26: risk levels.** Tools are low, medium or high risk; one gate in every ReAct agent
  decides run, approve or refuse from the risk and who is speaking.
- **Step 27: terminal agent.** Read-only `run_command`: an allowlist with argument checks, no
  shell, paths inside `~/projects`, secrets denied.
- **Step 28: prompt layout + profiles.** Standard system/user split, so llama-server reuses the
  cached system prompt; per-model prompt profiles (`qwen3`); routing benchmark added. Routes
  went from 42/48 to 45/48, and reply time from 1.26 s to 0.98 s.
- **2026-11-09: venv rebuild.** Stale packages dropped and `karen_venv` rebuilt from
  `requirements.txt`, with missing deps added and torch builds pinned. A shim in
  `evaluation/__init__.py` fixes ragas's removed `ChatVertexAI` import.
- **2026-11-09: no resume after a crash.** `VirtualAssistant.run()` resumed whenever `state.next`
  was set, so after a `GraphRecursionError` the next query was fed to the crashed run as an
  interrupt answer. It now resumes only when a task is actually waiting on `interrupt()`.
- **2026-11-09: ReAct tool-round cap.** A model retrying refused tool calls (terminal agent on
  Windows) looped until `GraphRecursionError`. `AgentBase._invoke_with_retry` now allows 5 tool
  rounds per request, then calls the model without tools so it answers with what it has.
- **2026-11-09: memory prompt layout.** Recency questions were answered from old episodic hits
  sitting next to the query. The memory section is now facts, then "Older conversations", then
  "Recent conversation" right above the query, every exchange with its `[YYYY-MM-DD HH:MM]` time.
- **2026-11-09: session recall fixes.** "What did I ask before that?" looped (window of 3) and old
  episodes leaked in as current ("email to Aditya"). Window raised to 10; episodes already in the
  window are dropped from recall; the memory headers label past sessions vs this session.
- **2026-11-10: one command starts the stack.** `python -m main` now starts the services listed in
  `config.local.yaml: ecosystem` (Docker Desktop + Redis container, llm-server, then Veronica) and
  waits for each port before Karen builds. Already-running services are reused; servers Karen
  started stop when it exits (the Redis container stays up).
- **2026-11-11: episodic memory is an action log.** The Qdrant `episodic` and `semantic` stores and
  fact extraction are gone: they stored raw chat (wrong answers included) and events as facts. Each
  action step is now an `episodes` row (resolved task, reply, outcome) with its tool calls in
  `episode_tool_calls`, recorded the same way for every tool; failures are `ToolException`s, so
  the status is structured, not parsed. The conversation prompt sees the 5 latest episodes
  (any session) as timestamped action lines above the recent conversation.
- **2026-11-11: turn log and episodes.** Every exchange is now a `turns` row (the step rows became
  `turn_steps`/`step_tool_calls` under it), and `python scripts.py build-episodes` groups unprocessed
  turns into `episodes` (observation, action, outcome, tags, importance, parent) with one LLM call, so
  "email failed → try again → sent" is one event. Status, agents and tools come from the steps, not the LLM.
- **2026-11-11: Qdrant as a server.** Karen connects to the Qdrant server (`docker compose up -d qdrant`,
  `config.yaml: qdrant.url`, `QDRANT_URL` in Docker) instead of file mode, which allows one process:
  the Celery worker will write episode vectors while Karen runs. Documents re-index on first start.
- **2026-11-11: reminders fire again.** Nothing ran the Celery worker since the one-command startup
  (2026-11-10), so reminders were queued in Redis but never fired. The worker is now an `ecosystem`
  entry (port-less services are supported) and a `worker` service in `docker-compose.yml`.
  Qdrant joined the `ecosystem` too (`docker start qdrant-ecosystem`), so it no longer needs a manual start.
- **2026-11-11: an event stream for clients; reminders no longer depend on --mode.** `GET /events`
  (SSE) streams what Karen publishes to Redis (`notifications/events.py`), starting with fired
  reminders; `GET /reminders?fired_since=` catches a client up. Delivery is `config.yaml:
  reminders.channels` (discord, speak, events) instead of the mode in Redis, so `api` mode no longer
  drops reminders. Discord reminders always go to the webhook channel, not the last chat channel.
- **2026-11-12: model calls through the gateway.** `llm.base_url` now points at the LiteLLM gateway
  (`~/projects/gateway`, :4000) instead of llm-server directly; `LLM_SERVER_API_KEY` holds Karen's
  gateway key. The ecosystem launcher starts the gateway after llm-server.
- **2026-11-12: separate benchmark key.** `bench_routing.py` defaults to `BENCH_API_KEY` (gateway key
  `bench`, no limit), so benchmark bursts don't count against Karen's 60 rpm limit.
- **2026-11-13: episodes built in the background.** A separate Celery worker (`memory-worker`, queue
  `memory`) builds episodes every 15 min, one LLM call per run (`config.yaml: episodes`). Its own worker because a hung
  LLM call (300 s timeout, 2 retries) would otherwise hold up reminders on the solo-pool worker.
  Beat is its own `celery-beat` process on Windows (`-B` isn't supported there), `-B` in Docker.
  A run claims its turns before saving, so the task and the script can't make duplicates.
  Monitoring left the beat schedule.
- **2026-11-13: episodes cut at pauses; truer status.** A batch now ends at its last pause of at least
  `episodes.gap_minutes` (5), so a back-and-forth stays one episode; a minimum age cut today's email
  exchange into three. A step with no tool call is `no_action` and doesn't count as an action, Karen's
  own turns no longer blank an episode's speaker, and Veronica's `{"error"}` results now arrive as
  failed calls. Builder prompt: no 0.5 to copy for importance; recipients count as people.
- **2026-11-15: recall from episodes.** The conversation prompt's memory now shows the 5 latest
  episodes (observation, what Karen did, outcome, status), then the action steps of turns not built
  into an episode yet, then the recent conversation. Before, it showed the 5 latest raw steps, so one
  multi-turn event filled every slot and pushed older ones out.
- **2026-11-15: episodes recalled by similarity.** Recall shows the 3 latest episodes (for "what did
  I ask last?") plus up to 3 older ones whose MiniLM embedding is at least 0.3 cosine-similar to the
  message, so "did my email to Aditya go?" finds it days later. Karen embeds an episode the first time
  it's a candidate and stores it (`episodes.embedding`); the memory worker loads no model, which would
  put a second copy on the GPU. Existing databases need `ALTER TABLE episodes ADD COLUMN embedding JSON`.
- **2026-11-17: document search in the loop.** The single loop had no document retrieval, which the
  router graph runs on every chat turn. `search_documents` (`tools/document_tools.py`) wraps the
  HybridRetriever with the same similarity gate; the model calls it when needed. Medium risk, so guests
  are refused; output is untrusted. Registered at startup via `ToolRegistry.register`.
- **2026-11-17: router and supervisor removed.** The single loop is the only graph. Removed the router,
  supervisor, conversation graph, the reminder/system/terminal/email/music agents and their prompts, the
  agent registry and `ActionAgent`, `bench_routing.py`, and the `orchestration` switch. The old design is
  at git tag `supervisor-final`. Karen's own capabilities are listed in `core/capabilities.py`.
- **2026-11-18: services no longer inherit Karen's secrets.** `start_ecosystem` passed Karen's
  environment (with `.env` loaded) to the services it starts; Docker Compose prefers that over the
  gateway's own `.env`, so LiteLLM used Karen's `LLM_SERVER_API_KEY` upstream and every call got a 401.
  `core/ecosystem.py` now strips Karen's `.env` secrets from the child environment.
- **2026-11-21: semantic memory rebuilt.** A `facts` table (the record) indexed in Qdrant (`karen_facts`,
  re-synced from the table each run), fed by a fact extractor on the memory worker (`memory/semantic.py`,
  beat task `extract_facts`, MiniLM on its CPU): one LLM call per settled batch, user's words only, returning
  add/update/delete against the related known facts. Recall adds up to 5 similar facts above the events.
- **2026-11-24: episodes indexed in Qdrant too.** Episode vectors moved out of `episodes.embedding`
  into the Qdrant collection `karen_episodes`, embedded by the builder (MiniLM on the worker's CPU)
  instead of at recall, so a reply never pays for embedding. Facts and episodes now share one index
  class (`memory/vectors.py`, re-synced from the table each run); recall falls back to the latest 3.
- **2026-11-24: facts extracted every 5 min.** `facts.extract_every_minutes` 15 → 5. The 5-min pause
  rule already keeps the extractor from reading a conversation halfway through, so the longer timer only
  delayed recall; a run with no unread turns makes no LLM call.
- **2026-11-26: parallel tool calls by label.** Tools carry `read_only` and `parallel_safe`. The gate
  and `tools` split each reply: parallel-safe calls run together, calls after one that changes
  something wait ("Not run") so the model sees its result first (the benchmark's email sent before a
  failed reminder), and approval covers only what runs. A tool raising a non-`ToolException` now
  fails only its own call instead of the whole round. A question anywhere in a reply is asked and
  the other calls wait for the answer (before, only a first `ask_user` was seen, leaving calls unanswered).
  `parallel_tool_calls` stays unset: llama-server then allows several calls only when the model's
  template can render them (on for Qwen3.5), and the split decides what actually runs.
  `run_command` is `read_only` (git's optional index refresh turned off) but not `parallel_safe`:
  recursive grep, du and find over the projects folder are heavy, so it runs alone.
- **Agent bench reports pass^k.** Besides the pass rate (pass^1) it reports pass^k (τ-bench): the
  chance a case passes all k of k runs, k = runs per case. It separates flaky cases from consistent
  failures and works on old result files too, since it's computed from per-case pass counts.
- **Don't act on a failed step.** When a reminder failed, the loop still emailed that it was set, and
  once stopped, it claimed it had sent the email. The loop rule now says what to reply (what failed,
  what was held back, ask before going on); the bench gained `reply_lacks` to catch false claims.
- **Current time in the prompt.** The user turn says `Now: <date>, <time>` instead of only the date.
  Given the date alone, the loop made up a time ("10:00 AM") rather than call current_time; now a time
  question needs no tool call. The bench pins that clock to its canned 6:42 PM (`_BenchClock`).
- **LLM calls labelled for Argus.** `llm/client.py` sends gateway `metadata` with every call: the
  role as `generation_name` and a `role:` tag, and the thread as `session_id` (`llm_session()`, set by
  `VirtualAssistant.run`). A conversation is one session in Argus; no Langfuse code in Karen.
- **Bench results in Argus.** `evaluation/agent_bench/to_argus.py` uploads a results file as a
  Langfuse experiment (dataset `karen-agent-bench`, one item per case): per-case pass rate, pass_all,
  calls, tokens and time; per-run pass^1 and pass^k. Each case trace joins its run's session.
- **Harder bench cases + claim check.** 20 new cases (47 total): tool failures, exact arguments,
  similar tools, 3-4 step chains, injection in emails and track names. They exposed the loop writing
  "I've created a reminder" without calling the tool; `LoopAgent` now checks the final reply for
  reminder/email claims whose tool never ran and sends the model back once. Bench: 138/141.
- **Bench `--real-tools`.** Runs the read-only tools for real (time, battery, list reminders,
  terminal, web search, Veronica's reads) to measure real tool latency; anything that changes
  something stays fake and case overrides still win. Results and Argus runs carry `real_tools`.
- **Bench tool accuracy.** The tool part of scoring is its own check; each run records `tools_ok`
  and the report (and Argus experiment) gives tool accuracy: right tool calls, whatever the reply
  said. Separates wrong tool use from wrong wording in the pass rate.
- **Alembic migrations + the vault (personal knowledge, step 1).** `init_db()` now runs `upgrade
  head` under a file lock, backing up first; the existing `karen.db` was checked against the
  models and stamped at baseline `0001`, rows kept. Vault: `D:/Vault`, its own git repo.
- **Document index rewrite (personal knowledge, step 2).** The vault and `data/documents` go into
  one collection (`karen_docs`), chunked by heading, with stable ids and server-built BM25 vectors;
  sync by content hash (kept in the payloads) embeds only changed files and drops deleted ones.
  Replaces per-folder collections and the in-memory BM25. Qdrant URL is `127.0.0.1`: `localhost`
  cost 2 s per connection on Windows.
- **Qdrant on a named volume.** On the Windows bind mount (`data/qdrant_storage`) collection
  deletes failed (`Permission denied`) and writes timed out. `qdrant-ecosystem` now uses the
  `qdrant_storage` volume; docs re-indexed and memory vectors refilled from SQLite.
- **Document search by speaker (personal knowledge, step 3).** One Qdrant query (dense + BM25,
  weighted RRF, filtered to the access levels the speaker may read, taken from graph state via
  InjectedState), then the reranker; no match below a reranker score of -8 (measured, replaces the
  0.3 cosine). Passages cite `file#section`; each search is a retriever observation in Argus.
- **Retrieval eval (personal knowledge, step 4).** `evaluation/retrieval/run.py` scores 31 golden
  questions (kept in the vault: they describe private notes) per pipeline stage. MiniLM baseline
  with the reranker: hit@1 0.87, hit@5 1.00, MRR 0.91. The -8 reranker cutoff dropped 4/23
  answerable questions (ms-marco scores overlap: -11.1 vs -11.2), so it's off and the model judges
  the passages; 6 new bench cases (no-match, injection in a note, guest) pass 18/18.
- **Karen edits notes (personal knowledge, step 5).** `list_notes`, `read_note`, `create_note`,
  `append_to_note`, `update_section` over the vault (`document_services/vault.py`): paths stay
  inside, writes are atomic, each change is a git commit by "Karen" and reindexed. Reads follow
  `access`; changes are `owner_only` (new ToolSpec flag). No file watcher: search syncs first.
