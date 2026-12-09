# Karen — Claude Working Notes

Karen is a LangGraph-based personal assistant.

**More detail:** the ecosystem site (`~/projects/ecosystem`, separate repo: `karen.html`,
`karen-graph.html`, `karen-agents.html`, `karen-memory.html`, `interfaces.html`, `flows.html`,
`decisions.html`) is the architecture reference. Also: `docs/history.md` (what changed and
why), `docs/backlog.md` (pending fixes, new features, upgrades), `orchestrator/agents/agents.md`
(per-agent nodes, state, gotchas), `docs/deployment-guide.md`. Read the relevant part before
changing a subsystem.

---

## How to work in this repo

These guidelines lean toward caution over speed. For trivial tasks, use judgment.

**1. Think before coding.** Don't assume, don't hide confusion, surface tradeoffs.
- State your assumptions. If you're unsure, ask.
- If there's more than one reading of the request, lay them out; don't pick one silently.
- If a simpler approach exists, say so. Push back when it's warranted.
- If something is unclear, stop, name what's confusing, and ask.

**2. Simplicity first.** Write the minimum code that solves the problem, nothing speculative.
- No features beyond what was asked, and no abstractions for code used once.
- No "flexibility" or configurability nobody asked for.
- No error handling for impossible cases.
- If you wrote 200 lines and 50 would do, rewrite it. Would a senior engineer call it overcomplicated?

**3. Surgical changes.** Touch only what you must; clean up only your own mess.
- Don't "improve" nearby code, comments or formatting, and don't refactor what isn't broken.
- Match the existing style, even if you'd do it differently.
- Unrelated dead code: mention it, don't delete it.
- Remove imports, variables and functions that *your* change made unused, nothing older.
- The test: every changed line traces back to the request.

**4. Goal-driven execution.** Define success criteria and loop until they're verified.
- "Add validation" → write tests for invalid input, then make them pass.
- "Fix the bug" → reproduce it first (a test or script), then make it pass.
- "Refactor X" → the same checks pass before and after. In this repo that usually means an
  offline harness with a stubbed LLM; prompt changes need an agent benchmark run.
- For multi-step work, state a short plan with a check per step: `1. [step] → verify: [check]`.

The guidelines are working if diffs carry fewer unneeded changes, fewer rewrites come from
overcomplication, and clarifying questions come before implementation, not after mistakes.

**Keeping the docs current:** new pending work goes in `docs/backlog.md`; when an item is done,
remove it there and add it to `docs/history.md` as one 2–3 line bullet (what changed and why,
no logs or test transcripts). Design changes go in the ecosystem pages.
This file holds only instructions and rules.

---

## Rules

**Graph and agents**
- Every branch ends at `store_memory`, never `END`. That's what guarantees every exchange lands in memory.
- A turn is one agent loop (`orchestrator/loop.py`) over every tool in `ToolRegistry`. A new
  ability is a tool (`tools/catalog.py`, or `tool_policy` for MCP), not a new graph node. A separate
  agent only when it earns it (its own multi-step workflow, or isolating untrusted content: research),
  exposed to the loop as one tool.
- An interrupted node **re-runs from the top** on resume, so keep code before `interrupt()`
  side-effect free. Every `tool_call` must be answered by a `ToolMessage` with a matching id.
- Interfaces call only `VirtualAssistant.run(query, thread_id, speaker_id)` and branch on
  `result["pending"]`. No `graph.invoke`, `Command` or config in interface code.

**Tools and safety**
- Every local tool declares a `risk`. Anything that sends, pays, posts or deletes for good is `high`.
- A new Veronica tool needs a `config.yaml: tool_policy` entry (group + risk). Unlisted means
  group `veronica`, risk `high`, and no agent binds it.
- Permissions are enforced in code by the gate. A prompt rule is not a security boundary.
- A tool that needs to know who is speaking takes it from graph state
  (`Annotated[dict, InjectedState]`, as `search_documents` does), never from a model argument.
- Changes to the vault go only through `document_services/vault.py` (path checks, atomic write,
  a git commit as "Karen", reindex). Tools that change the owner's things are `owner_only`.
- Tool docstrings and return values are prompts the LLM reads; write errors it can act on.

**LLM and prompts**
- Prompts use the standard split: system = role, persona, rules, format; user = this turn's data,
  **query last**. Keep per-call values (time, query, memory) out of system messages, because that
  keeps llama-server's prompt cache warm.
- Send plain `{role, content}`. The chat template is llama-server's (from the GGUF); never wrap
  prompts in model tokens yourself. Per-family tweaks go in `llm/prompts/profiles/`.
- Thinking is set per role (`config.yaml: llm.thinking`); only `research` thinks. The switch is
  `chat_template_kwargs.enable_thinking` (model-specific). `reasoning_effort` is ignored by this build.
- Run JSON from the model through `utils.strip_code_fences()` before parsing.
- Never hardcode "Boss" or a name in a reply; use `llm.prompts.addressed(text, speaker)`.

**MCP**
- From sync code, talk to `MCPClient` only through `call_tool_sync()` / `run_coro()`. Never
  `asyncio.run()` or a new event loop: the SSE session is bound to the client's persistent loop.
- No background health polling and no ping before a call. Status is checked live when asked.

**Config, secrets, logging**
- Read config only through `settings.CONFIG`. Machine paths go in `config.local.yaml`, never `config.yaml`.
- Secrets live only in `.env` (`LLM_SERVER_API_KEY`, `BENCH_API_KEY`, `VERONICA_API_KEY`, `KAREN_SERVER_ACCESS_KEY`,
  `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` for eval uploads to Argus),
  never in `config.yaml`. The API never returns raw exception text.
- Use `get_logger(__name__)`; no `print()`.

**Environment and data**
- Install into `karen_venv` (Python 3.10) from `requirements.txt`; Docker uses
  `requirements.docker.txt`. Keep torch/torchvision/torchaudio on matching cu121 builds, and don't
  unpin `datasets` (see `docs/backlog.md`).
- Model calls go through the gateway on port **4000** (LiteLLM, `~/projects/gateway`), which forwards
  to llm-server on **8100**. Karen's API mode uses 8000. Karen's Redis is **6380**, not 6379.
- Qdrant runs as a server (`docker compose up -d qdrant`, port **6333**, `config.yaml: qdrant.url`).
  Start it before Karen; never open it in file mode (`QdrantClient(path=...)`). Use `127.0.0.1`,
  not `localhost`, in local URLs (Windows tries IPv6 first: +2 s per connection).
- Tests: `python -m pytest` (`tests/`). The indexer tests need the Qdrant server and are skipped
  without it.
- Schema changes go through Alembic (`database/migrate.py` has the workflow): edit `models.py`,
  `alembic revision --autogenerate`, review the file, commit both. Karen applies it at startup
  (after a backup). Never `create_all` or delete `data/karen.db` to change the schema.
- CI/CD is paused (runs manually only), so a push to `main` doesn't deploy today. Still don't
  push to `main` without being asked.
