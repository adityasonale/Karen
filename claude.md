# Karen — Claude Working Notes

## Project Overview
Karen is a LangGraph-based personal virtual assistant with voice support, RAG, and dual-layer memory.
Every LLM call goes to **llm-server** (`~/projects/llm-server`, separate repo) over its OpenAI-compatible API, which serves **local models only** (currently Qwen3.5-9B Q4_K_M via llama-server, on the Windows laptop's RTX 4060). Multiple personas (Karen, Friday, Eve).

---

## Project Structure

```
Karen/
├── main.py                         # Entry point (--mode online/chat/api)
├── settings.py                     # Global config constants (KAREN_MODE set at runtime)
├── config.yaml                     # Shared runtime config (thresholds, llm, celery) — portable defaults
├── config.local.yaml               # This machine's overrides, gitignored (see config.local.example.yaml)
├── utils/
│   ├── __init__.py                 # Shared utilities (cosine_similarity, preprocess_response, etc.)
│   └── logger.py                   # Centralised logging — get_logger(__name__)
│
├── core/
│   ├── assistant.py                # VirtualAssistant: builds and runs the LangGraph
│   ├── capabilities.py             # CapabilityCatalog: what Karen can do, live (agents + MCP tools)
│   ├── identity.py                 # Profile, ProfileDirectory: who is speaking (speaker id → profile)
│   ├── tools.py                    # ToolSpec, ToolRegistry: every tool (local + MCP) with its group and labels
│   └── container.py                # AppContainer: DI container, init_db(), sets KAREN_MODE in Redis
│
├── orchestrator/
│   ├── __init__.py
│   ├── state.py                    # GraphState TypedDict (shared graph state)
│   ├── nodes.py                    # Retired — replaced by agents/
│   ├── builders.py                 # GraphBuilder: wires agents into LangGraph subgraphs
│   ├── checkpoint.py               # InMemorySaver (prod checkpointer not yet implemented)
│   ├── langgraph_service.py        # Empty placeholder
│   └── agents/
│       ├── __init__.py             # Exports all agents
│       ├── agents.md               # Per-agent architecture reference (nodes, state fields, gotchas)
│       ├── base.py                 # AgentBase: shared should_continue/extract_response/retry for ReAct agents
│       ├── router.py               # RouterAgent: binary LLM call → "conversation" or "action"
│       ├── registry.py             # ACTION_AGENTS — the one place action agents are registered
│       ├── supervisor.py           # SupervisorAgent: memory-aware action planner (agents from registry.py)
│       ├── conversation.py         # ConversationAgent: hybrid RAG + memory + LLM (returns text only)
│       ├── reminder.py             # ReminderAgent: ReAct loop → create_reminder tool → finalize
│       ├── system.py               # SystemAgent: ReAct → current_time / current_date / battery_status
│       ├── terminal.py             # TerminalAgent: ReAct → run_command (read-only allowlist, ~/projects)
│       ├── research.py             # ResearchAgent: plan-and-execute research subgraph
│       ├── mcp_status.py           # MCPStatusAgent: reads cached MCP server status (no live ping)
│       ├── email.py                # EmailAgent: ReAct + HITL → the "email" tool group (approval for send_email)
│       ├── music.py                # MusicAgent: pure ReAct (no HITL) → Spotify tools via Veronica
│       └── memory.py               # MemoryAgent: store_memory node — persists every exchange (all routes)
│
├── llm/
│   ├── client.py                   # create_chat_model(role) → ChatOpenAI pointed at llm-server
│   ├── completions.py              # classify_route / plan_actions / converse / extract_memories
│   └── prompts/
│       ├── __init__.py             # KarenPrompts: (system, user) pairs for the non-agent calls
│       ├── _shared.py              # Shared prompts (router, supervisor, agents, memory, research)
│       ├── _karen.py               # Professional, formal persona
│       ├── _friday.py              # Warm, proactive persona
│       └── _eve.py                 # Affectionate, expressive persona
│
├── memory/                         # Memory layer — agents use only Memory (memory.py)
│   ├── memory.py                   # Memory: recent() · recall() · remember() · clear_session()
│   ├── short_term.py               # ShortTermMemory: last N exchanges, in process
│   ├── long_term.py                # EpisodicStore, SemanticStore — the only code that knows their payloads
│   ├── extraction.py               # FactExtractor: exchange → durable facts (LLM call)
│   ├── formatting.py               # The only place memory becomes prompt text
│   └── vector_store.py             # VectorStore interface + QdrantVectorStore
├── document_services/
│   ├── document_loader.py          # DocumentLoader: load/split docs + Qdrant collection indexing
│   └── hybrid_retriever.py         # HybridRetriever: BM25 + Qdrant fused via RRF
├── background_worker/
│   ├── thread_worker.py            # ThreadWorker for non-blocking in-process tasks
│   ├── worker.py                   # Celery app instance + config
│   ├── tasks.py                    # fire_reminder + system-metric tasks (Celery)
│   └── reminder_scheduler.py       # ReminderScheduler: fallback polling thread (60s interval)
├── modules/
│   ├── response_module.py          # Speaker (TTS) — prints + speaks
│   └── speech_recognition_module.py # Listen(): mic capture + Google SpeechRecognition transcription
├── tools/
│   ├── catalog.py                  # LOCAL_TOOLS: Karen's own tools as ToolSpecs (group + labels)
│   ├── reminder_tools.py           # create_reminder (@tool, UTC datetime, schedules Celery task)
│   ├── interaction_tools.py        # ask_user (@tool, dummy — intercepted by ask_node, never executes)
│   ├── system_tools.py             # SystemAgent tools (current_time/date, battery_status) + monitoring metrics
│   ├── terminal_tools.py           # run_command: allowlisted read-only commands, no shell (TerminalAgent)
│   └── browser_tools.py            # Google, Youtube, StackOverflow
├── mcp_client/
│   ├── __init__.py                 # Exports MCPClient, MCPServerConfig, build_langchain_tools
│   ├── mcp_client.py               # MCPClient: connects to MCP servers (stdio/SSE), calls tools
│   └── mcp_tool_adapter.py         # Converts MCP Tool objects → LangChain StructuredTools (typed args)
├── embedding_engine/               # Embedding utilities
├── database/
│   ├── database.py                 # SQLAlchemy engine, SessionLocal, init_db()
│   ├── models.py                   # Reminder model (due_at DateTime UTC, is_done Boolean)
│   └── create_db.py                # Manual one-time script (superseded by init_db())
├── session_store/                  # Session persistence
├── interface/
│   ├── cli/
│   │   └── cli_controller.py       # CLIInterface: runs graph, prints state["response"]
│   ├── discord/
│   │   └── bot.py                  # DiscordBot: stores channel_id in Redis on each message
│   └── api/
└── docs/
```

---

## LangGraph Architecture (Current)

### Main Graph Flow
```
User Query
    ↓
[RouterAgent]      — binary LLM call → "conversation" or "action"
    ↓
[SupervisorAgent]  — agent list from agents/registry.py → sets route to specific agent name
    ↓                         ↓
[conversation_graph]    [action_handler]
    ↓                         ↓
    └────→ [store_memory] ←───┘      — MemoryAgent: persists the exchange (all routes)
                ↓
               END
```
- The supervisor's conditional edge is **binary** — `conversation` → `conversation_graph`,
  everything else → `action_handler`. Specific-agent fan-out happens only inside
  `action_handler`, which is generated from the agent registry — see "Adding an action agent".
- **All branches must end at `store_memory`, not `END`** — that convergence is what
  guarantees every agent's exchange lands in memory (see MemoryAgent in `agents/agents.md`).

### conversation_graph (subgraph)
```
similarity_search → generate_response        (same in every mode — returns text only;
                                               the CLI speaks it, see CLI section)
```
`similarity_search` runs hybrid retrieval (BM25 + Qdrant via RRF) — see Hybrid RAG section.

### action_handler (subgraph) — generated from the registry
```
Routes on state["route"] set by the supervisor; one node per registered agent:
  reminder                  → reminder_graph
  system                    → system_graph
  terminal                  → terminal_graph
  research                  → research_graph (ResearchAgentWrapper around its own-state subgraph)
  mcp_status                → mcp_status_graph (single node, no subgraph)
  email                     → email_graph
  music                     → music_graph
```

### Adding an action agent — one place
`orchestrator/agents/registry.py: ACTION_AGENTS` is the only registration point. An agent
class implements `ActionAgent` (`agents/base.py`):

| Member | Purpose |
|---|---|
| `name`, `description` | What the supervisor sees; `name` is also the route and node name (`<name>_graph`) |
| `extra_routes` | More `{route: description}` the supervisor may pick that run this agent (none use it today) |
| `capability` | Optional user-facing phrase for "Known Systems" (reminder, research, system); MCP-backed agents leave it empty |
| `untrusted_output` | `True` if its response carries external content (research) — later plan steps get it marked as data |
| `from_container(container)` | Gathers its own dependencies (LLM, its tools from `container.tools`, MCP client) |
| `build(checkpointer)` | Returns its LangGraph node: a compiled subgraph or a callable |

ReAct agents subclass `AgentBase`, whose `build_react_graph()` builds the standard
agent → tools → agent … → extract loop. Agents take their tools from the tool registry by
group (`container.tools.group("music")`) — see "Tool registry" below. `agent_routes()` raises
on duplicate route names.
`GraphState.route` is a plain `str` since routes come from the registry. The capability
registry in `settings.py` (what Karen tells users it can do) is still separate.

### ReAct subgraphs: reminder, system, music, email — one shape (`AgentBase.build_react_graph`)
```
agent → should_continue ─ "ask"  → ask  — interrupt(): clarifying question, resume → agent
                        ─ "gate" → gate — per call, from its risk and who is speaking:
                                          run → tools · approve → interrupt(), yes → tools / no → agent
                                          refuse → "not allowed" ToolMessages → agent
                        ─ "end"  → extract → END
tools → agent (loop back)
```
- **Every tool call passes `gate_node`** (`agents/base.py`), which asks the tool registry:
  `ToolRegistry.decide(tool, relationship)` → `run` / `approve` / `refuse` from
  `core/tools.py: PERMISSIONS` (see "Tool registry"). One refused call → nothing in that message
  runs and every call gets a `ToolMessage` saying why; any call needing approval → one
  `interrupt()` listing every such call; yes-variants run them all, anything else → a
  "declined" `ToolMessage` for every call + back to `agent`
- Before Step 26 only the email agent had a gate, and it fired on **every** tool call
  (reading email asked "send this email? To: ?"). Now any agent asks before a high-risk call —
  a high-risk tool added to music would be gated too
- `tools` loops back to `agent` so the LLM can react to the result; `extract` reads the final
  `AIMessage.content` into `state["response"]`
- `ask_node` — the LLM calls the dummy `ask_user` tool (bound to LLM, **not** in ToolNode) for
  missing info; `ask_node` intercepts it, `interrupt()`s, and delivers the answer as the
  ToolMessage result. Only agents with `can_ask = True` bind `ask_user` (email today); the node is
  in every subgraph. Porting `ask_user` to reminders is now just `can_ask = True` + its prompt
- `gate`/`ask` have **no static out-edges** — they route via `Command(goto=...)`
- Subclasses set `tool_group`, `can_ask`, and how the approval question reads
  (`approval_prompt`, `declined_message`, `approval_fields`, `describe_call()`). `EmailAgent`
  overrides these so a send reads exactly as before (to/cc/subject/body, "Send it? (yes/no)");
  other tools get a generic "You are about to run <tool>:" listing their arguments, sanitized
- Approval text adds the hidden-character warning and, when `untrusted_context` is set (web
  research earlier in the plan), the "derives from web research" warning — for every agent now
- Music stays effectively approval-free for the owner: its tools are low/medium risk. HITL rule
  of thumb is now encoded as risk: irreversible + outward-facing → high (asks); reversible +
  personal → medium (acts). See MusicAgent in `agents/agents.md`
- Both interrupts surface through `graph.invoke()` returning `__interrupt__`; `VirtualAssistant.run()`
  detects and resumes this (see "Interface unification" below) — every interface (CLI/Discord/API)
  gets this for free, no interface-specific interrupt handling needed for any future HITL agent

### mcp_status_node — single node, no ReAct loop
`MCPStatusAgent.check_node` pings the MCP server's `ping` tool **live, on demand** when the
user asks — no background polling. Design stance: Karen is a *client* in the ecosystem; server
health monitoring is an infrastructure concern (Veronica's own job), not something every
client should heartbeat. For actions, no pre-check either — the tool call itself is the
freshest check, and failures are handled at call time. See `agents/mcp_status.py`.
(A background `MCPHealthChecker` poller existed briefly and was removed for this reason.)

---

## Key Design Details

### GraphState fields (`state.py`)
| Field | Type | Purpose |
|---|---|---|
| `query` | str | User input |
| `context` | str | Full hybrid search results |
| `content` | str | RAG content injected into LLM (empty if max score < threshold) |
| `response` | str | Final LLM response (printed by CLI) |
| `route` | str — `conversation` / `action` / a registered agent route / `complete` | Router/supervisor decision |
| `score_info` | List[Tuple[float, str]] | (cosine_similarity, text) pairs from semantic leg |
| `thread_id` | str | Session ID for checkpointing |
| `memory` | List[Tuple[str, str]] | Historical conversation |
| `reminder` | dict | Legacy field — kept in state, not actively used by ReAct flow |
| `messages` | Annotated[list[BaseMessage], add_messages] | ReAct message accumulator |

### LLM calls (`llm/client.py`, `llm/completions.py`)
All LLM traffic goes to **llm-server** (separate repo, `~/projects/llm-server`) via its
OpenAI-compatible `/v1/chat/completions`. Karen owns every prompt; llm-server is
prompt-agnostic and only sees finished messages.

| Function (`llm/completions.py`) | Role | Used by | Returns |
|---|---|---|---|
| `classify_route(query, memory)` | `router` | `RouterAgent` | raw text, caller validates `conversation`/`action` |
| `plan_actions(query, agents, memory)` | `supervisor` | `SupervisorAgent` | raw JSON plan text, `_parse_plan` parses it |
| `converse(query, memory, content=None)` | `conversation` | `ConversationAgent` | reply; uses the RAG-content prompt when `content` is set |
| `extract_memories(query, response)` | `memory_extraction` | `memory.extraction.FactExtractor` | raw JSON list text |

ReAct agents (reminder, email, music, system, terminal) get `create_chat_model()` (role
`agent`) and call `bind_tools()` on it directly; research gets role `research`. Each role's
chat model is cached (`lru_cache`) and reused.

**Thinking per role** (`config.yaml: llm.thinking`, true/false, unlisted → `default`): one
hybrid model (Qwen3.5-9B) serves both modes. `create_chat_model` always sends
`extra_body={"chat_template_kwargs": {"enable_thinking": <bool>}}` (from the `qwen3` prompt
profile's `request_extras`), which llama-server
applies to the chat template. Only `research` thinks; everything else, tool-calling agents
included, runs with thinking off. The old `reasoning_effort` field was dropped: this
llama.cpp build ignores it, and Qwen then thought until the 8192-token context ran out and
returned empty `content`. The flag is model-specific (it's a chat-template variable that
Qwen3/3.5 templates read); a different model may need a different one. The thinking length cap is
llama-server's `--reasoning-budget` in llm-server's `models.yaml`.

**Prompt layout** (`llm/prompts/`), the standard system/user split: the **system message** is
who the model is and how it behaves (role, persona, rules, output format, capabilities, the
agent list, who is speaking); the **user message** is this turn's data (memory, documents),
**query last**. Persona system prompt order: persona → reply rules (`rules` in each persona
file) → known systems → identity, most stable first. Keep per-call values (time, query, memory)
out of system messages; ReAct agents' `{today}` is day-only on purpose. The old layout put
instructions and lists in the user message after the query. A side benefit of the standard
layout: the system message stays the same from turn to turn, and llama-server saves a cache
checkpoint where the last user message starts, so it reuses the system message even on hybrid
models (Bonsai, Qwen3.5).

**Prompt profiles** (`llm/prompts/profiles/`, `config.yaml: llm.prompt_profile`): how one model
family wants its prompts, kept apart from what the prompts say. Two layers make prompting
model-specific: the **chat template** (special tokens, e.g. Qwen's `<|im_start|>`) is
llama-server's, from the GGUF's Jinja template (llm-server passes `--jinja`); Karen sends plain
`{role, content}` and must not wrap prompts itself. The **profile** is Karen's: a
`PromptProfile` with `reminders` (role → one line appended to the user message after the query)
and `request_extras(role, thinking)` (request fields, e.g. Qwen's `enable_thinking`). Used by
`llm/completions.py: _complete` (router, supervisor, conversation, memory extraction) and by
`create_chat_model` for every call's extras. ReAct agents' prompts don't get reminders yet (their
message lists grow over the tool loop). `qwen3` reminds every plain call of its output format:
without it, on Qwen3.5-9B, the router once answered `play` and conversation replies doubled in
length with unrequested commentary (an invented battery level). The `base` profile sends no
thinking switch, so a hybrid model thinks on every call under it. New model family: a module in
`profiles/`, register it in `profiles/__init__.py`, set `llm.prompt_profile`, and compare with
`evaluation/bench_routing.py --profile <name>`.

**Prompt layout** (`llm/prompts/`), the standard system/user split: the **system message** is
who the model is and how it behaves (role, persona, rules, output format, capabilities, the
agent list, who is speaking); the **user message** is this turn's data (memory, documents),
**query last**. Persona system prompt order: persona → reply rules (`rules` in each persona
file) → known systems → identity, most stable first. Keep per-call values (time, query, memory)
out of system messages; ReAct agents' `{today}` is day-only on purpose. The old layout put
instructions and lists in the user message after the query. A side benefit of the standard
layout: the system message stays the same from turn to turn, and llama-server saves a cache
checkpoint where the last user message starts, so it reuses the system message even on hybrid
models (Bonsai, Qwen3.5).

**Prompt profiles** (`llm/prompts/profiles/`, `config.yaml: llm.prompt_profile`): how one model
family wants its prompts, kept apart from what the prompts say. Two layers make prompting
model-specific: the **chat template** (special tokens, e.g. Qwen's `<|im_start|>`) is
llama-server's, from the GGUF's Jinja template (llm-server passes `--jinja`); Karen sends plain
`{role, content}` and must not wrap prompts itself. The **profile** is Karen's: a
`PromptProfile` with `reminders` (role → one line appended to the user message after the query)
and `request_extras(role, thinking)` (request fields, e.g. Qwen's `enable_thinking`). Used by
`llm/completions.py: _complete` (router, supervisor, conversation, memory extraction) and by
`create_chat_model` for every call's extras. ReAct agents' prompts don't get reminders yet (their
message lists grow over the tool loop). `qwen3` reminds every plain call of its output format:
without it, on Qwen3.5-9B, the router once answered `play` and conversation replies doubled in
length with unrequested commentary (an invented battery level). The `base` profile sends no
thinking switch, so a hybrid model thinks on every call under it. New model family: a module in
`profiles/`, register it in `profiles/__init__.py`, set `llm.prompt_profile`, and compare with
`evaluation/bench_routing.py --profile <name>`.

**JSON from local models**: `_parse_plan` and memory extraction run the output through
`utils.strip_code_fences()` first — local models often wrap JSON in ```json fences.

**Retries** are ChatOpenAI's own (`max_retries`, default 2): connection errors, 429 and 5xx,
including llm-server's 503 when the local model is busy. `AgentBase._invoke_with_retry` is
now a plain `invoke` (name kept so the agents didn't change).

### Config (`settings.py: load_config()`)
- `settings.CONFIG` is the one loaded config: `config.yaml` with **`config.local.yaml`**
  (gitignored, per machine) deep-merged on top — nested dicts merge, anything else replaces.
  `main.py` and `evaluation/run_eval.py` use `settings.CONFIG`; nothing else opens `config.yaml`
- `config.yaml` holds portable defaults: model paths are Hugging Face IDs
  (`sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), downloaded
  on first use. Machines with copies on disk point at them in `config.local.yaml`
  (`config.local.example.yaml` has the Mac and Windows paths). Don't edit paths in `config.yaml`
- Env vars still win where `settings.py` reads one (`MINILM_MODEL_PATH`, `LLM_SERVER_URL`, …)
- `config.local.yaml` is also in `.dockerignore`; the container uses defaults + compose env vars

### Logging (`utils/logger.py`)
- `get_logger(__name__)` — call at the top of every module
- **Console**: coloured by level (DEBUG=cyan, INFO=green, WARNING=yellow, ERROR=red)
- **File**: rotating, written to `logs/karen.log` (5 MB × 5 backups)
- **Level**: controlled by `LOG_LEVEL` env var (default `INFO`; set `DEBUG` to see everything)
- All `print()` calls replaced across the codebase — use the logger instead

### Hybrid RAG (`document_services/hybrid_retriever.py`)
- `HybridRetriever` wraps Qdrant (semantic) + BM25 (keyword) search
- Both retrievers fetch `k` candidates (default 5), fused via **Reciprocal Rank Fusion (RRF)**
- RRF formula: `score(d) = Σ weight / (60 + rank)` — smoothing constant 60 is standard
- Semantic score from Qdrant leg used as quality gate (threshold check, default 0.3)
- If max semantic score ≥ threshold → inject hybrid-ranked content into LLM
- If below threshold → no RAG content, fall back to pure conversation
- Tunable in `config.yaml`:
  ```yaml
  hybrid_search:
    k: 5
    bm25_weight: 0.4
    semantic_weight: 0.6
  ```
- `DocumentLoader.load_and_split_documents()` loads raw split docs (used by both Qdrant and BM25)
- `DocumentLoader.create_or_load_collection()` populates Qdrant `documents` collection; skips if already indexed
- BM25 index is in-memory, rebuilt at every startup from raw documents
- Single `QdrantClient(path="data/qdrant_db")` shared across `Memory` and document retrieval
- Single `EmbeddingServices` (MiniLM) shared across both to avoid loading the model twice
- Qdrant collections: `documents` (RAG), `episodic` (conversation history), `semantic` (extracted facts)

### create_chat_model(role) — the one LLM factory (`llm/client.py`)
- Returns `ChatOpenAI(base_url=llm.base_url, model=llm.model, ...)` — LangChain is only a
  thin client here; which model serves the call is llm-server's concern
- `llm.model` is a model name from llm-server's `models.yaml`, e.g. `qwen3.5-9b`
  (`llamacpp/<name>` also works)
- `LLM_SERVER_URL` env overrides `llm.base_url` (docker-compose uses it);
  `LLM_SERVER_API_KEY` (one of llm-server's `API_KEYS`) lives only in `.env` — missing → `RuntimeError`
- Run llm-server on **8100** (`uvicorn main:app --port 8100`): Karen's API mode uses 8000

### Capabilities — built live (`core/capabilities.py: CapabilityCatalog`)
- **Not hand-maintained anymore** (Step 21). Karen's own capabilities come from the action agents'
  `capability` phrases (registry); external ones come from the **live MCP tool registry**, grouped
  by server (`<server>__<tool>` names, first sentence of each tool's description). Configured
  servers with no tools loaded are reported as "not connected right now"
- Rendered **per call**, so it follows `MCPToolRegistry.update()` when `MCPStatusAgent` reconnects
  Veronica — no restart needed. Injected into `RouterAgent` and `ConversationAgent`; passed to
  `KarenPrompts` as arguments (no global state)
- Feeds two prompts:
  1. `karenKnownSystems` — appended to every persona system prompt, so the conversation
     agent knows what Veronica *is* and what she provides (keeps the "check status live,
     don't answer from memory" instruction)
  2. `karenRouter`'s `{capabilities}` rule — "using or querying any of these capabilities
     is an action, even when phrased as a question" — `action_capabilities()`, the external
     tools only (Karen's own abilities are routed by the supervisor's agent list)
- **Why the router needs this**: the conversation/action boundary depends on what Karen can
  do, not on the sentence — "what's playing?" is grammatically a question and only an action
  because a now_playing capability exists. Bit twice before generalising: "is Veronica up?"
  (hand-written rule, Step 9) and "what song is playing?" (music, Step 14)
- The router rule is now only as good as **Veronica's tool descriptions** — write them by
  *function* ("Report the track currently playing"), not noun ("Spotify")
- Behaviour change vs the static list: with Veronica down, conversation says it's not
  connected instead of advertising Gmail/Spotify, and the router gets no external tools

### Tool registry (`core/tools.py`, `tools/catalog.py`, `config.yaml: tool_policy`)
- **Every tool Karen can call, described once**, as a `ToolSpec`: the LangChain tool, its
  `group`, its **`risk`**, its `source` (`local` or the MCP server) and two labels:
  | Label | Meaning | Today |
  |---|---|---|
  | `untrusted_output` | result is external content, treat as data | `search_tool` |
  | `asks_user` | the call is a question for the user, answered by interrupt | `ask_user` |
- **Risk** — what happens if the call is wrong (Step 26; replaced the `requires_approval` flag):
  | Risk | Meaning | Tools |
  |---|---|---|
  | `low` | no side effects, nothing private | time, date, battery, `now_playing`, `search_track`, web search, `ping`, `ask_user` |
  | `medium` | changes the owner's own things reversibly, or reads private data | reminders (all four), `play`/`pause`/`next_track`/`add_to_queue`, `read_emails`, `run_command` |
  | `high` | can't be undone, or reaches other people / the outside world | `send_email` |
- **`PERMISSIONS`** (`core/tools.py`) turns (relationship, risk) into a decision; the gate in
  every ReAct agent enforces it (see "ReAct subgraphs"):
  | | low | medium | high |
  |---|---|---|---|
  | owner | run | run | **approve** |
  | family | run | run | refuse |
  | guest | run | refuse | refuse |
  A relationship not in the table, or a missing speaker, counts as guest. Today every interface
  passes no speaker id → owner, so only "high asks first" has an effect; the other rows start
  working when voice recognition / per-user ids pass a real speaker. Enforced in code, not the
  prompt — the prompt's guest rule is not a security boundary
- Two sources: **local tools** in `tools/catalog.py: LOCAL_TOOLS`; **MCP tools** read **live**
  from the `MCPToolRegistry` on every call (a reconnect shows up at once), labelled by
  `config.yaml: tool_policy`. An MCP tool with no policy entry → group = its server name,
  **risk `high`** (unknown means strictest), no labels. Every local tool must declare a risk
- `ToolRegistry`: `specs()`, `spec(name)`, `group(name)`, `asking_tools()`,
  `decide(name, relationship)`, `asks_user(name)`. Built once in `AppContainer` as `container.tools`.
  `decide()` lets an unknown tool name through: the agent's ToolNode can only run tools it holds
  and answers anything else with an error the model reads
- Agents bind by group (`AgentBase.tool_group`): reminder → `reminders`, system → `system`,
  email → `email` (+ `ask_user`), music → `music`; research takes `search_tool` from it
- Startup fails on a misspelt policy key, an unknown risk level, a local tool without a risk (a
  typo must not silently drop an approval) or a duplicate local tool name. The old
  `requires_approval` key is rejected
- `container.mcp_tool_registry` is always an `MCPToolRegistry` (empty until `init_mcp()` fills it,
  updated in place) — with no MCP servers configured, email/music used to crash startup on `None`
- **Groundwork for the single agent loop** (agreed target, not built): the loop will read every
  tool and its labels from here, and its policy node will be `gate_node`'s logic. The
  `group` field is for picking tools per turn later, once there are too many to send them all
- **Adding a tool**: local → a `@tool` + one `ToolSpec` in `tools/catalog.py`; MCP → add it in
  Veronica + a `tool_policy` line with its group and risk. Same group as an agent's → that agent
  binds it, no agent edit. Anything that sends, pays, posts or deletes for good is `high`

### Reminder Tool (`tools/reminder_tools.py`)
- `@tool` decorated, works with LangChain `ToolNode`
- Params: `title`, `description`, `due_time`, `due_date` (optional)
- `due_time` accepts both absolute (`"10:00 PM"`) and relative (`"in 2 hours"`, `"in 30 minutes"`) expressions
- Parsed via `dateparser` — handles natural language, absolute, and relative times
- Converted to UTC-aware datetime via `tzlocal()` + `astimezone(utc)`
- Stores `due_at` as UTC DateTime in DB
- **Guardrail**: rejects reminders set in the past with a clear message
- After saving, schedules `fire_reminder.apply_async(args=[reminder.id], eta=due_at)`
- Displays time back to user in local timezone

### Background Reminder Checker (`background_worker/`)
- **Celery** (`worker.py`) — separate process, connects to Redis on port 6380
- **`fire_reminder` task** (`tasks.py`) — fires at `due_at` via ETA scheduling (exact delivery, no polling)
- **`ReminderScheduler`** (`reminder_scheduler.py`) — fallback polling thread (60s), catches anything missed
- **Mode-aware notifications:** ✅
  - `online` → instantiates `Speaker` in Celery process → speaks + prints
  - `chat` → reads `discord_channel_id` from Redis → POSTs to Discord REST API (v10)
  - `api` → webhook (TODO)
- **On startup** (`container.py`) — `_reschedule_pending_reminders()` reschedules all pending reminders from DB
- **Timezone** — all datetimes stored as UTC, displayed in local time
- **Known issue** — duplicate tasks if Karen restarts before reminder fires (no-op due to `is_done` check). Fix: store `celery_task_id` in DB (requires Alembic)

### Mode & Redis
- On startup: `settings.KAREN_MODE = mode` (in-process) + `redis.set("karen_mode", mode)` (cross-process)
- Discord bot stores `discord_channel_id` in Redis on every message received
- Celery worker reads both from Redis at task fire time
- Redis for Karen runs on port `6380` (separate from work Redis on `6379`)

### Database (`database/`)
- `init_db()` called on startup — tables auto-created
- `Reminder` model: `id`, `title`, `description`, `due_at` (DateTime UTC), `is_done`, `created_at`
- **No migrations** — schema changes require deleting `karen.db`. Fix: Alembic (deferred)

### Speaker identity (`core/identity.py`)
- **Interfaces decide who is speaking; the core only uses it.** `VirtualAssistant.run(query,
  thread_id, speaker_id=None)` → `ProfileDirectory.get(speaker_id)` → `state["speaker"]`
  (`{id, name, relationship}`). No id → `default_speaker` (the owner); **an unknown id → guest,
  never the owner**. A resumed run keeps the speaker it started with
- Profiles in config: `profiles: {<id>: {name, relationship}}`, `default_speaker`.
  `relationship` is `owner` | `family` | `guest`. Real names only in `config.local.yaml`
  (gitignored); `config.yaml` has `name: null`
- Rendered as a ~55-token "Who you are talking to" block (`KarenPrompts.identity`,
  `karenIdentity*` in `_shared.py`) into the persona system prompt **and** every ReAct agent's
  (`llm.prompts.with_identity`): reminder, email, music, system. Router, supervisor, research
  and memory extraction don't get it
- Personas no longer name anyone; each has an `address` dict per relationship (Karen: "Sir"/"Boss",
  Friday: "Boss", Eve: "darling"/"love" for the owner; neutral or reserved for guests)
- **Fixed (non-LLM) replies** — "Email tools are unavailable{addr}.", MCP status, CLI/Discord
  error messages — go through `llm.prompts.addressed(text, speaker)`: `{addr}` becomes the
  persona's `term_of_address` for that relationship (", Boss" / ", love" for the owner; nothing
  for a guest). Never hardcode "Boss" in a reply — use `addressed()`
- Today every interface passes no id, so it's always the owner — behaviour unchanged. **Later**:
  voice recognition next to `Listen()` (enrolled voices → id, confidence threshold), Discord user
  ids / API keys → ids, then per-relationship permissions enforced in code (which agents a guest
  may use; memory per user via `memory.for_user(id)`) and owner confirmation for outward actions
  even when the voice matched — the guest rule in the prompt is not a security boundary

### Memory Architecture (`memory/`)
**One front object: `Memory`** (`memory/memory.py`), built in `AppContainer` and injected into
the agents. Agents never see the deque, Qdrant, payload layouts or the extraction prompt.

| Method | Used by | Returns |
|---|---|---|
| `recent(k)` | router (`k=1`), supervisor (`k=3`) | last k exchanges as `User: …\nKaren: …` text |
| `recall(query)` | conversation | memory section: recent conversation + known facts + relevant past conversation |
| `remember(query, response, route)` | `MemoryAgent.store_node` | — |
| `clear_session()` | — | empties short-term |

- **Short-term**: `ShortTermMemory` — in-process deque (`short_term_mem_context_size`, 3). One per
  process, not per `thread_id` (one user); making it per thread only changes `short_term.py`
- **Episodic**: Qdrant `episodic` — payload `{text, timestamp, source_query}`
- **Semantic**: Qdrant `semantic` — payload `{fact, timestamp}`, facts from `FactExtractor`
- Payload layouts are known only to `long_term.py`; prompt text is built only in `formatting.py`
  (routing calls see `Karen:`, the conversation prompt sees `Assistant:` — kept as tuned)
- Long-term lookups embed the query once, search both stores, drop hits under `min_score` (0.35);
  a failed lookup logs a warning and recall falls back to short-term only
- Config (`short_term_memory`, `long_term_memory`) is passed in by the container — `memory/`
  reads no settings itself

**All memory writes go through `MemoryAgent.store_node`** (`agents/memory.py`), the
`store_memory` node where every branch converges; it is one call, `memory.remember(...)`.
The policy lives in `Memory.remember`:
1. No response → nothing stored
2. Short-term append — inline, every exchange incl. greetings (the next query must see it)
3. Trivial-exchange guard — conversation-route queries under `min_query_words` (4) skip
   long-term storage. Action routes are never skipped
4. `executor.dispatch(_store_long_term)` on the ThreadWorker — episodic write first, then fact
   extraction + semantic write, so a failed extraction never loses the episodic record.
   Zero latency on the hot path
- `FactExtractor` strips code fences, requires a JSON list, keeps non-empty strings; any failure → `[]`
- Trade-off: if Karen is killed right after responding, an in-flight background write is lost —
  accepted, beats adding latency to every exchange
- Inspect stored memories with `python scripts.py memory` (Karen must be stopped — file-based
  Qdrant is single-process)

### CLI (`interface/cli/cli_controller.py`)
- Talks only to `VirtualAssistant.run()` — no `graph.invoke()`, `Command`, or `config` in this
  file at all anymore (see "Interface unification" below)
- **Interrupt resume loop**: `while result["pending"]` → print `result["question"]` → get the
  next input → `assistant.run(answer, thread_id)` — the human lives in this loop, not inside
  the graph; `run()` internally figures out invoke-vs-resume, CLI just keeps calling it
- **Per-query try/except**: the `try` wraps only one iteration's query handling, not the whole
  `while True` loop — a tool error is caught, logged, a "that one slipped past me, Boss" message
  printed, and the loop continues to the next query. `KeyboardInterrupt` is a `BaseException`
  (not `Exception`), so it isn't caught here and still exits cleanly via the outer `try` (fixed
  a real bug: previously any exception anywhere in a query silently ended the whole CLI session,
  requiring a manual restart)
- **The CLI does the speaking** (Step 21): the graph only returns text. Conversation replies →
  `Speaker.speak()` (which also prints); action responses → printed. Without a speaker, printed
- Action responses (reminders etc.) always printed by CLI
- **Print check is `route != "conversation"`**, not a route whitelist — previously a hardcoded
  tuple that had to be updated every time a new agent/route was added (bit `mcp_status`, `email`,
  and `music` in turn); now any new route is handled automatically with zero CLI changes
- **Input source**: `_get_input()` returns `Listen()` (mic) or `input()` (typed), switched by
  `settings.INPUT_MODE` (`config.yaml: input_mode`) — `"voice"` default, `"text"` for testing.
  Used for both the main query loop and the interrupt-answer prompt, so voice mode stays
  consistent through a HITL confirm/ask exchange too

---

## Multi-Agent Refactor Plan

### Step 1 — Stable Graph Structure ✅ DONE
### Step 2 — Split Nodes into Agent Classes ✅ DONE
### Step 3 — Supervisor Node ✅ DONE
### Step 4 — Tool Use + ReAct Loop ✅ DONE
### Step 5 — Background Reminder Checker ✅ DONE
- Celery + Redis for persistent, reliable scheduling
- Mode-aware notifications: online (TTS) ✅, chat (Discord) ✅, api (webhook) TODO
- Reschedules pending reminders on startup from DB

### Step 6 — Advanced RAG ✅ IN PROGRESS
- Hybrid search (BM25 + Qdrant + RRF) ✅ DONE
- Document RAG migrated from FAISS to Qdrant ✅ DONE (all three collections now in one QdrantClient)
- Cross-encoder reranking — TODO
- Query rewriting — deferred (adds latency, low benefit for direct personal assistant queries)

### Step 7 — Production Checkpointer (TODO)
- Replace `InMemorySaver` with PostgreSQL or Redis-backed saver

### Step 8 — MCP Client Integration ✅ DONE
- Karen is now an MCP client — connects to external MCP servers at startup
- `mcp_client/mcp_client.py` — `MCPClient` manages sessions (stdio + SSE transports) via `AsyncExitStack`
- `mcp_client/mcp_tool_adapter.py` — converts MCP `Tool` objects into LangChain `StructuredTool` via dynamic Pydantic model generation
- Tools namespaced as `{server_name}__{tool_name}` to prevent collisions across servers
- `AppContainer.init_mcp()` — async method called from `main.py` via `asyncio.run()` after sync init
- `config.yaml` `mcp_servers: []` — empty by default, zero-impact when no servers configured
- External MCP server project named **Veronica** (separate repo, separate deployment)
- Veronica exposes Gmail and future integrations as MCP tools; Karen connects via SSE
- Any project (Karen, LeapCRM, etc.) can connect to Veronica — it is infrastructure, not project-specific

### Step 9 — MCP Status Check + Email Agent ✅ DONE
- `MCPStatusAgent` (`agents/mcp_status.py`) — single node, routed via new `mcp_status` route. Originally read cached status from a background `MCPHealthChecker` poller; the poller was **removed in Step 12** and the agent now pings live on demand
- Fixed a real bug found along the way: `MCPClient` now owns one persistent background event loop for its whole lifetime (`run_coro()`, `*_sync()` wrappers) — previously `asyncio.run()`-per-call closed the loop the SSE session was bound to, breaking any call after the first
- `EmailAgent` (`agents/email.py`) — ReAct loop identical in shape to `ReminderAgent`, bound to `veronica__send_emails` (filtered from `container.mcp_tools`), routed via new `email` route
- Router prompt gained one explicit rule (checking an MCP server's status is `action`, not `conversation`) and personas gained a static `karenKnownSystems` blurb describing Veronica — both needed because generic rules alone misrouted/confused these requests
- (Agent list later moved from `config.yaml` into `agents/registry.py`, Step 20.) It consolidated `send_email`/`read_email` into one `email` entry, mirroring how `ReminderAgent` groups multiple tools under one route

### Step 10 — Centralised MemoryAgent ✅ DONE
- `MemoryAgent` (`agents/memory.py`) — single `store_memory` node at the end of the main graph, after `conversation_graph` and `action_handler` converge; persists every exchange from every agent (previously only the conversation agent wrote memory — reminders/research/email left no trace)
- `ConversationAgent` no longer writes memory (calls removed from `llm_chain_node`); it only reads
- Zero hot-path latency: short-term is an inline deque append; episodic + semantic writes run on `ThreadWorker` via `save_exchange_memory` (`background_worker/tasks.py`)
- Trivial-exchange guard: conversation queries under 4 words skip long-term storage (keeps greetings out of episodic); action routes always stored
- Supervisor conditional edge collapsed from a 7-entry map to binary (conversation vs action) — new agent routes only need registering inside `action_handler`
- `scripts.py` added at project root — test functions to dump episodic/semantic memory (`python scripts.py memory`)
- Veronica SSE connection now authenticated: `VERONICA_API_KEY` env → settings → `Authorization: Bearer` header

### Step 11 — Human in the Loop (EmailAgent) ✅ DONE
- `confirm_node` in `EmailAgent` — mandatory approval gate before `send_emails` executes;
  `interrupt()` + `Command(goto=...)` (see email_graph section above)
- `ask_node` + `ask_user` dummy tool (`tools/interaction_tools.py`) — clarifying questions pause
  the run instead of ending it; answers resume directly, bypassing router re-classification
- CLI gained the interrupt resume loop (`interface/cli/cli_controller.py`) — generic, handles
  interrupts from any future HITL agent with no further CLI changes
- `karenEmailAgentSystem` prompt: instructs LLM to use `ask_user` for missing info instead of
  guessing (docstrings of tools are LLM-facing prompts — same for tool return values)
- Two Veronica-side fixes found during testing:
  - Auth middleware rewritten from `@app.middleware("http")` (BaseHTTPMiddleware) to pure ASGI —
    BaseHTTPMiddleware buffers responses and **breaks SSE streams** (`AssertionError` in
    `starlette/middleware/base.py`, connection died right after auth passed)
  - `send_email` tool: validate recipient format before calling Gmail + catch `HTTPStatusError`
    and return Gmail's actual error message — tool return values are read by the LLM, so vague
    errors ("400 Bad Request") produce wrong recovery behavior ("Email isn't connected")
- Key mechanics learned: interrupted node **re-runs from the top** on resume (keep pre-interrupt
  code side-effect-free); every `tool_call` must be answered by a `ToolMessage` with matching
  `tool_call_id`; `interrupt()` requires checkpointer + thread_id (InMemorySaver suffices
  in-process); `store_memory` runs once per run at END — interrupt Q&A is never stored in memory
  (final response should summarize the send so episodic memory captures the content)

### Step 12 — Cleanup pass ✅ DONE
- Prompt banners: every prompt in `llm/prompts/_shared.py` now has a `#####`-style header
  naming it and noting where it's used
- `karen.db` moved to `data/karen.db` (`database/database.py` URL + makedirs guard); removed
  from git tracking; `karen.db`/`dump.rdb` gitignored; root `dump.rdb` deleted (start Redis
  with `--dir ./data`)
- `MCPHealthChecker` background poller **removed** — see "No background health polling" in the
  MCP section for the ecosystem rationale; `MCPStatusAgent` now pings live on demand
  (constructor takes `mcp_client`, not `health_checker`)

### Step 13 — Routing context + lazy reconnect ✅ DONE
- **Lazy MCP reconnect**: `MCPClient.ensure_connected(_sync)` — `MCPStatusAgent` ensures a
  session before pinging, so "Veronica started after Karen" now reports online instead of
  being stuck offline until a Karen restart. Reconnect-on-demand chosen over a background
  retry loop deliberately (pull-shaped usage; a background loop is only justified if Veronica
  ever *pushes* events to Karen)
- **Supervisor got conversation memory** — previously classified follow-ups like "recheck it"
  with zero context (fallback sent them to `_AGENT_NAMES[0]` = reminder). Now receives the
  last 3 exchanges from short-term memory. Root cause was context starvation at the
  classifier, NOT a memory-engine bug — router already had (1 exchange of) memory
- **`agents` payload field**: LLM request contract gained a proper `agents` field
  (llm_client → LLMRequest → groq_service); the supervisor's agent list no longer hijacks
  the `memory` field
- **Email prompt**: ask_user answers may be literal text OR a description ("write a short
  professional leave application") — LLM instructed to compose from descriptions, not paste
  them verbatim
- Found along the way: Discord bot and API server passed `config={"thread_id": ...}` without
  the `configurable` wrapper — checkpointing in those modes was broken. Fixed properly in Step 15.

### Step 14 — MusicAgent + capability registry ✅ DONE
- Veronica gained Spotify tools; Karen gained `MusicAgent` (`agents/music.py`) — pure ReAct,
  same shape as `ReminderAgent`, routed via new `music` route
- **Deliberately no HITL** (no confirm, no ask_user): wrong track is cheaper to correct
  conversationally than to gate; prompt tells the LLM to pick sensibly for vague requests
  instead of asking. HITL rule of thumb established: irreversible + outward-facing → confirm
  gate (email); reversible + personal → act directly (music)
- Tool filter in `core/assistant.py` is an **explicit allowlist** of the six namespaced names
  (`veronica__search_track/play/pause/next_track/add_to_queue/now_playing`) — no shared
  prefix, so substring matching (the email filter's approach) was not an option
- No `{today}` in `karenMusicAgentSystem` — music has no temporal reasoning (trimmed the
  copy-paste from the email template)
- **Capability registry** (see its own section above): "what is the current song playing?"
  misrouted to conversation — same bug class as "is Veronica up?" from Step 9. Instead of
  another hand-written router rule, `settings.py` gained `INTERNAL_CAPABILITIES` +
  `EXTERNAL_SYSTEMS`; `KarenProviderPrompts.__init__` formats them into `karenKnownSystems`
  and the router's `{capabilities}` rule. `_shared.py` now holds pure templates only
- Registration points for the new route at the time: config.yaml agents list, `GraphState.route`
  Literal, `action_handler` map, CLI print whitelist (third agent bitten by it), capability
  registry — collapsed to one place in Step 20 (the registry), plus the capability registry

### Step 15 — Interface unification (`VirtualAssistant.run()`) ✅ DONE
- **The problem**: CLI, Discord, and API each reimplemented "invoke vs resume, detect
  `__interrupt__`, build `config`" independently. Discord/API additionally tracked their own
  `pending_interrupts: set[thread_id]` by hand, and both had the malformed `config` bug above.
- **The fix**: `VirtualAssistant.run(query, thread_id) -> dict` is now the single entrypoint
  every interface calls. It uses `graph.get_state(config).next` to detect whether a thread is
  currently paused on an interrupt — LangGraph already tracks this, so the three separately
  hand-rolled `pending_interrupts` trackers were redundant. Returns a stable contract:
  `{pending, question, response, route}`.
  ```python
  state = self.graph.get_state(config)
  if state.next:
      result = self.graph.invoke(Command(resume=query), config=config)
  else:
      result = self.graph.invoke({"query": query}, config=config)
  ```
- **Interfaces became thin adapters** — no `Command`, `config`, or `pending_interrupts` in
  `cli_controller.py`, `bot.py`, or `server.py` anymore. Each just calls `assistant.run(...)`
  and branches on `result["pending"]`. A new interface (web chat, Slack, etc.) needs zero
  LangGraph knowledge to add, and a new HITL agent needs zero interface changes to support.
- **CLI print check** became `route != "conversation"` instead of a route whitelist (see CLI
  section above) — same "close the class of bug, not just this instance" reasoning.
- **Found and fixed along the way**: Discord's `pending_interrupts` check used
  `if thread_id and self.pending_interrupts:` (checks "is the set non-empty at all", not "is
  *this* thread_id in it") — harmless today only because `thread_id` is a single hardcoded
  value for everyone; would have misfired under per-user thread_ids. Fixed to
  `if thread_id in self.pending_interrupts:` — moot now since this step removed the set
  entirely, but the bug class (truthy-check vs membership-check) is worth remembering.

### Step 16 — Shared ReAct plumbing (`AgentBase`) ✅ DONE
- `ReminderAgent`, `MusicAgent`, `EmailAgent` had byte-for-byte identical `should_continue`,
  `extract_response`, and `_invoke_with_retry` — new `orchestrator/agents/base.py: AgentBase`
  holds all three; each agent now subclasses it and keeps only its own `agent_node`
  (`EmailAgent` also overrides `should_continue` for its extra `ask` branch)
- `_invoke_with_retry`'s actual retry loop moved one layer further, into
  `llm/llm_service.py: invoke_with_tools()` — mirrors `get_llm_response()`'s role (the
  HTTP-mediated invocation path) but for the direct in-process tool-calling path. `AgentBase`'s
  method is now a one-line pass-through. Rationale: `create_chat_model()` (construction) and
  `_invoke_with_retry()` (invocation) of the same object were split across two unrelated
  packages (`llm/` vs `orchestrator/agents/`) for no good reason
  - **Not** routed through `llm_server`/`get_llm_response()` itself — tool-calling needs the
    full `BaseChatModel` interface (`bind_tools`, message history, `.tool_calls`), a
    fundamentally different shape than that function's flat string-in/string-out contract, and
    would add a network hop per ReAct turn for no benefit (`llm_server` exists to isolate heavy
    local-model loading, which doesn't apply to Groq)
  - Retry log lost the per-agent class-name tag (`[EmailAgent] Retrying...` → generic
    `"Retrying tool-calling LLM invoke..."`) as the cost of being a standalone function

### Step 17 — Voice input ✅ DONE
- `modules/speech_recognition_module.py: Listen()` — was written early but never wired to
  anything; now the CLI's actual input source (`INPUT_MODE` setting, see CLI section)
- **STT engine switch**: `config.yaml: stt_service` — `"sr"` (free, `speech_recognition`'s
  `recognize_google`) or `"groq"` (`whisper-large-v3`, meaningfully more accurate, reuses the
  existing `GROQ_API_KEY`). Audio *capture* (mic energy-threshold auto-start, silence
  auto-stop) is identical either way; only the final transcription call differs
- **Bug found along the way**: `Groq.speech_to_text()` (`llm/providers/groq.py`) hardcoded
  `("audio.webm", audio_bytes, "audio/webm")` for the upload — but `speech_recognition`'s
  `AudioData.get_wav_data()` produces WAV, not webm. Was unused until now, so no callers broke;
  fixed by defaulting `filename`/`content_type` to WAV (still overridable for other sources)
- **Debugging note, not a design decision**: hit repeated `UnknownValueError` (recognizer heard
  audio but couldn't transcribe it) even with `recognize.adjust_for_ambient_noise()` added.
  Diagnosed by saving `audio.get_wav_data()` to `session_store/debug_audio.wav` and listening
  to it — confirmed capture was clean, meaning the free `recognize_google` engine itself was
  the weak link, not the mic/environment. Switching `stt_service: "groq"` was the actual fix
- No wake-word / no button by design — mic auto-starts on speech via energy threshold, no
  gating beyond the existing `wakeup_commands`/`sleep_commands` (which already work unchanged
  on transcribed text, since the graph only ever sees a plain query string regardless of source)

### Step 18 — Error resilience + info-disclosure fixes ✅ DONE
- **CLI crash resilience**: the `try/except` wrapped the *entire* `while True` loop — one
  uncaught exception (e.g. a tool error) ended the whole CLI session, requiring a manual
  restart. Moved to wrap only the per-query body (see CLI section above)
- **API error detail leak**: `/chat`'s except block did `raise HTTPException(..., detail=str(e))`
  — sent the raw exception text straight back to the caller, potentially leaking tool names,
  arguments, file paths. Fixed to log the full exception + traceback server-side
  (`logger.error(..., exc_info=True)`) and return a generic `"Something went wrong processing
  your request."` instead — full detail stays in `logs/karen.log`, nothing internal leaves
  the process. Discord/API's own crash resilience (per-message/per-request try/except) already
  existed before this session — only CLI lacked the structural isolation, since it's a single
  blocking loop with no framework underneath giving it that for free
- Error messages standardized to match Karen's voice ("That one slipped past me, Boss — go
  ahead and try again.") across CLI and Discord instead of a generic string

---

### Step 19 — llm-server client, local models only ✅ DONE
- **All LLM calls moved to llm-server** (separate repo) over OpenAI-compatible
  `/v1/chat/completions`, via `ChatOpenAI(base_url=...)` (`llm/client.py`). Deleted Karen's own
  HTTP LLM server and string-keyed dispatch (`llm_server.py`, `llm_client.get_llm_response`,
  `llm_service.py`, `llm/providers/`, `llm/local/`) — this supersedes Step 16's
  `invoke_with_tools()` and the `request_type` contract
- **Groq removed entirely** (`langchain-groq` → `langchain-openai`), including the Groq Whisper
  STT option from Step 17 (`stt_service` gone; Google SpeechRecognition remains — a local
  Whisper is the natural replacement) and the RAGAS evaluator's `ChatGroq`
- `get_llm_response(...)` call sites → named functions in `llm/completions.py`; prompt building
  moved from the old server into `KarenPrompts` (`(system, user)` pairs); dead local-model
  templates dropped
- Per-role `reasoning_effort` (`none` for router/supervisor/conversation/memory extraction)
- `strip_code_fences()` before JSON parsing (supervisor plan, memory extraction)
- `docker-compose.yml`: internal `llm-server` service removed; Karen → host's llm-server
- **Coding agent removed** (separate commit): `CodingAgent`, coding tools, `sbx` sandbox,
  `dummy_project`, `code` route
- **Verified end to end** (Karen → llm-server → llama-server → Bonsai, isolated copy of
  `data/`): conversation reply, reminder via ReAct tool call (6pm IST stored as 12:30 UTC),
  episodic memory, and semantic extraction (3 correct facts) all worked. Latency: see Known Issues

---

### Step 20 — Agent registry: one place to add an agent ✅ DONE
- Was six places: `config.yaml` agents list, `GraphState.route` Literal, `builders.py` (constructor
  param, per-agent `build_*_graph`, routing map entry, END edge), `core/assistant.py` construction,
  `agents/__init__.py` export, `settings.py` tool allowlist
- Now: `ActionAgent` contract (`agents/base.py`) + `ACTION_AGENTS` list (`agents/registry.py`).
  Each agent declares name/description/routes, builds its own deps (`from_container`) and graph
  (`build`); `action_handler`, the supervisor's agent list and `untrusted` routes are generated
- `SupervisorAgent` no longer reads `config.yaml` at import time; `_MUSIC_TOOL_NAMES` moved to
  `MusicAgent.TOOL_NAMES`; dead `_build_research_wrapper` removed
- Node renames: `research_node` → `research_graph`, `mcp_status_node` → `mcp_status_graph`
  (uniform `<name>_graph`). Supervisor prompt lists `general_action` right after `reminder`
  (same text, one position earlier)
- Verified offline (stubbed LLM, no servers): graph structure identical to before except the two
  renames; registering a throwaway agent in `ACTION_AGENTS` alone wired it end to end
  (supervisor prompt, node, route, a full turn), and duplicate route names are rejected

### Step 21 — Live capabilities, SystemAgent, speaking out of the graph ✅ DONE
- **Capabilities generated** (`core/capabilities.py`): from agents' `capability` + live MCP tools;
  `INTERNAL_CAPABILITIES` / `EXTERNAL_SYSTEMS` removed from `settings.py`. See Capabilities section
- **`general_action` replaced by `SystemAgent`** (`agents/system.py`): it used to send system
  requests to the reminder agent, which had no system tools. Now a ReAct agent with
  `current_time`, `current_date`, `battery_status` (`tools/system_tools.py`). Also fixed
  `get_battery_level()`, which built its dict but never returned it — the system monitor's
  `BatteryEvaluator` was getting `None`; it now returns `{}` on machines without a battery
- **Speaking moved to the CLI**: `speak_node` / `return_response_node` and the online/api
  conversation-graph split are gone; `build_graph()` no longer takes `mode`;
  `ConversationAgent` no longer takes a speaker. Same speak/print behaviour as before
- Verified offline (stubbed LLM, no servers): graph diff is exactly the intended one; catalog
  renders online/offline and follows registry updates; system tools return real readings on
  the Mac; a stubbed turn ran supervisor → system_graph → `battery_status` executed → reply;
  CLI speaks conversation, prints actions. Not yet tested against the real model

### Step 22 — Memory layer packaged (`memory/`) ✅ DONE
- Was spread over six places: agents read the raw deque and its dict keys, `ConversationAgent`
  knew the Qdrant payload layout and built the prompt text, writes were split across
  `MemoryAgent` / `background_worker/tasks.py` / `llm/completions.py`, three agents formatted
  memory their own way, and `memory_engine/` carried dead code (`get_context`, a mismatched
  `VectorStore.add` signature, `print` instead of the logger) and import-time config reads
- Now `memory/` with one facade, `Memory` (see Memory Architecture). `memory_engine/` deleted;
  `tasks.py` is Celery only; `utils.format_conversation_memory` removed; `MemoryAgent` takes
  only `memory`; Router/Supervisor/Conversation take `memory` instead of `memory_engine`
- Same Qdrant collections and payloads — existing data works unchanged
- Verified offline: a parity harness (in-memory Qdrant, fake embedder, stubbed LLM) produced
  byte-identical prompt inputs for router/supervisor/conversation and identical stored records
  before and after; graph shape identical; two full graph turns; extractor/failure edge cases;
  recall against a copy of real `data/qdrant_db` with the real MiniLM embedder

### Step 23 — Speaker profiles (`core/identity.py`) ✅ DONE
- The owner's name and "Boss" were hardcoded in all three persona prompts, and only conversation
  knew who it was talking to. Now one `profiles` config + `ProfileDirectory`; `run()` takes
  `speaker_id`; `state["speaker"]` feeds the persona and every ReAct agent's system prompt
- The seam for later voice recognition / multiple people: interfaces pass an id, nothing else moves
- Verified offline: directory (default, unknown → guest, bad config rejected, no name in committed
  config), identity block for each persona × relationship, unchanged conversation prompt when no
  speaker, a conversation turn and an action turn (SystemAgent) through the graph carrying the
  owner's identity; memory parity and graph shape unchanged

### Step 24 — Multi-step results fix ✅ DONE
- `ResearchAgentWrapper` wrote its answer straight into `agent_results` and set no `response`.
  Two bugs: (1) research after another agent → that agent's stale `response` was collected
  again (duplicated in the final reply); (2) research first → the supervisor saw no response, so
  `untrusted_context` stayed `False` and the email confirm gate **never showed its "derives from
  web research" warning** — in exactly the research → email case it exists for
- Fix: the wrapper reports through `response` like every agent (rule: **agents report only via
  `response`; only the supervisor writes `agent_results`**), and `_dispatch` clears `response`
  before each step
- Verified offline: reproduced both bugs first; after the fix no duplicates in any plan order,
  the untrusted flag set whenever research ran, and research → email's approval question carries
  the warning (fails without the fix); earlier suites unchanged

### Step 25 — Tool registry (`core/tools.py`) ✅ DONE
- Phase 1 of the move to a single agent loop: tools became the unit, described once with their
  labels. Agents now take tools by group from `container.tools` instead of each filtering on its
  own (email by substring `"email"`, music by a `TOOL_NAMES` allowlist, reminder/system/research
  by direct imports). `MusicAgent.TOOL_NAMES` removed; the groups live in `tool_policy`
- Fixed along the way: (1) the email approval gate fired for **every** tool call, so reading
  email asked "send this email? To: ?" — it now fires only for tools needing approval and shows
  every send in the message (Step 26 then made that a risk level); (2) the MCP adapter typed every argument as `str` — the LLM saw
  `max_results: string` and an integer argument was rejected before reaching Veronica; (3) with no
  MCP servers configured, email/music crashed startup (`None.get()`)
- Verified offline: the tools each agent binds are identical before/after except the intended
  type change (`max_results`, `limit` → integer with Veronica's defaults); a typed call now
  reaches the server; email graph changes only by the direct `agent → tools` path; the
  registry/adapter/gate suite (13 checks) and the earlier suites pass; the two bugs reproduced on
  `main` first. Not yet tested against the real model or a running Veronica

### Step 26 — Risk levels + one gate for every agent ✅ DONE
- `ToolSpec.risk` (`low` / `medium` / `high`) replaced the `requires_approval` flag; `PERMISSIONS`
  maps (relationship, risk) → run / approve / refuse (see "Tool registry"). Unlisted MCP tools are
  `high`; local tools must declare a risk. `tool_policy` entries now carry `risk`
- The approval gate moved from `EmailAgent` into `AgentBase.gate_node`, so reminder, system, music
  and email all share one ReAct shape (`agent → gate → tools`, plus `ask`). Closes the gap where a
  high-risk tool outside the email group would have run unasked. `EmailAgent` shrank to its
  prompt and how a send reads; `ask_user` support is `can_ask = True`
- Behaviour for the owner is unchanged: send_email still asks (same question text, byte for
  byte), everything else runs. Guests are now refused medium/high calls and family high calls —
  in code, before the tool runs — but no interface passes a non-owner speaker yet
- Verified offline: the permission table for each relationship; owner music runs unasked; guest
  refused medium, allowed low; a high-risk tool put in the music group asks first and declining
  runs nothing; reminders for owner/family/guest; family can't send email; the owner's email
  question is identical to before; a message with one refused call runs nothing; the earlier
  suites pass. Not yet tested against the real model

### Step 27 — Read-only terminal agent ✅ DONE
- `TerminalAgent` (`agents/terminal.py`) + `run_command` (`tools/terminal_tools.py`), group
  `terminal`, risk `medium`, untrusted output. Config: `config.yaml: terminal` (`roots`,
  `deny`, `timeout_seconds`, `max_output_chars`); override per machine in `config.local.yaml`
- The coding agent was removed as the largest attack surface (Step 19), so the restriction is
  in code: allowlist with per-command argument checks, `shell=False`, paths inside
  `~/projects` with symlinks resolved, secrets denied (also in recursive grep), hardened git,
  timeout, output cap, minimal env. Details in `agents/agents.md`
- Not included on purpose: anything that writes, interpreters/shells, network tools, `sudo`.
  Phase 2 (agreed, not built): separate high-risk tools you approve (run tests, start/stop services)
- In Docker `~/projects` doesn't exist, so every command is refused there until `terminal.roots`
  points at a mounted folder
- Verified offline: `python -m tools.terminal_tools` (refusals: unlisted commands, `../` and
  absolute escapes, a symlink out, a harmless-named symlink to `.env`, `.env`/`*.pem`/
  `config.local.yaml`, `find -exec/-delete/-fprint`, `grep -f/-R`, `git -c/--output/--ext-diff/
  HEAD:.env/branch NAME/push/checkout`; recursive grep returns no secrets; output capped);
  real commands against `~/projects`; through the agent graph with a scripted LLM: the owner's
  git call runs, a guest is refused by the gate, family runs, `.env` refused by the tool, the
  supervisor lists `terminal`, its route is untrusted. Not yet tested against the real model

### Step 28 — Prompt layout, prompt caching, prompt profiles 🚧 IN PROGRESS (branch `prompt-layout-caching`)
- **Prompt layout:** router, supervisor, conversation and memory-extraction prompts moved to the
  standard system/user split (see "Prompt layout" under LLM calls). Wording unchanged except
  memory extraction's "from this exchange" → "from the exchange you are given"
- **Caching verified on this machine** (Docker's llama-server `ac4cdde`, Qwen3.5-9B, `-np 1`):
  the stable system message is restored from a context checkpoint; different kinds of call don't
  evict each other, because llama-server's RAM prompt cache (`--cache-ram`, on by default, 8 GB)
  keeps each prompt and restores the matching one. No slot tuning needed. Old layout: ~0 cached
  tokens on router/supervisor; new: router 274 of ~340, supervisor ~516 of ~640
- **Prompt profiles** added (see "Prompt profiles"); `qwen3` fixed the two regressions the new
  layout showed (router `play`, long conversation replies)
- **Router capabilities** now include Karen's own (`CapabilityCatalog.action_capabilities`):
  "what time is it?" was routed to conversation because only Veronica's tools were listed
- **Benchmark** `evaluation/bench_routing.py` + `routing_dataset.yaml` (16 labelled turns, run in
  Karen's call order; route, agent plan, memory facts, llama-server timings per call). Run from
  each checkout; restart llama-server before each run. Results go to `evaluation/results/`
  (gitignored). Accuracy is identical across runs on one server but can move by a turn between
  restarts, so treat a one-turn difference as noise
- **Results, 3 runs each** (direct llama-server): main 42/48 routes, 27/33 plans, 39/42 facts,
  1.26 s to reply · branch + `qwen3` profile 45/48, 30/33, 36/42, 0.98 s; conversation replies the
  same length as main (~31 tokens)
- **Open:**
  1. ~~Memory extraction copying its own example~~ — the branch extracted "User is working on a
     project called Karen" from "what's the git status of the Karen repo?", word for word one of
     the extraction prompt's examples. Examples replaced with ones that can't collide with real
     conversation, plus a rule that a request or command is not a fact about the user. **Not yet
     benchmarked.** Both layouts also miss the fact in "I'm building a voice assistant called
     Karen" (the canned reply is "That's me!")
  2. ~~News routed to conversation~~ — the router's rule "conversation: ask a question, or get
     information" competed with Research. Conversation is now "answerable from general knowledge
     or the conversation so far", and a new rule makes current/live information (news, prices,
     weather, upcoming events) an action. **Not yet benchmarked**
  3. llm-server: log prompt/cached tokens and prompt time per call, tagged by kind of call
  4. On merge: ecosystem pages' footers to the merged commit (they cite this branch)

## Infrastructure & DevOps

### Docker
- Stack: `karen`, `redis`. llm-server is a **separate project**, run outside this stack on
  port 8100; the container reaches it at `http://host.docker.internal:8100/v1`
  (`extra_hosts: host-gateway`, needed on Linux)
- `requirements.docker.txt` — lean deps, CPU-only torch pinned to avoid CUDA downloads
- `MINILM_MODEL_PATH`, `LLM_SERVER_URL`, `CELERY_BROKER_URL`, `CELERY_BACKEND_URL` overridden via docker-compose environment

### CI/CD (GitHub Actions)
- CI: Docker build validation on every push/PR to `main`
- CD: SSH into GCP VM → `git pull` → `docker-compose up --build -d` on push to `main`
- Secrets: `GCP_SSH_PRIVATE_KEY`, `GCP_VM_IP`, `GCP_VM_USER`
- `command_timeout: 30m` on deploy step
- **Known bottleneck**: VM rebuilds Docker image from scratch on every deploy (~30 min). Fix: push image to GCR from CI, VM pulls pre-built image (deferred)

### GCP
- VM: `e2-medium`, `asia-south1-c`, Ubuntu 22.04
- Static IP reserved in VPC Network
- Service account: `karen-app` with `Storage Object Admin` role on the documents bucket
- VM runs as `karen-app` service account (no credentials needed in code)

### GCS Document Sync
- `USE_GCS=true` + `GCS_BUCKET_NAME=<bucket>` in VM `.env` enables sync
- On startup, `DocumentLoader.sync_from_bucket()` downloads all supported files from bucket to `data/documents/`
- Locally: `USE_GCS` defaults to `false` — reads from local disk as before
- Authentication handled automatically via the VM's attached service account

### LLMOps
- LangSmith tracing enabled via `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT=karen`
- Traces every LangGraph call — inputs, outputs, latency, token usage visible at smith.langchain.com

### Security
- `/chat` endpoint protected by `X-API-Key` header — key stored in `KAREN_SERVER_ACCESS_KEY` env var
- If key is not set → 500 (fail loud, not silently open)
- If wrong key → 403
- `/health` endpoint intentionally left open (no auth needed)
- llm-server requires an API key: Karen sends `LLM_SERVER_API_KEY` as a Bearer token
- API key generated with `secrets.token_urlsafe(32)` — cryptographically secure

### Performance Fixes
- Embedding model (`HuggingFaceEmbedder`) loaded once at startup in `EmbeddingServices.__init__()` — not on every query
- `graph.invoke()` runs in thread pool via `loop.run_in_executor()` — does not block the FastAPI event loop

---

## MCP Architecture

### Karen ↔ Veronica
```
Karen (MCP Client)          Veronica (MCP Server — separate repo)
  MCPClient ──── SSE ──────► Gmail tools
  MCPToolAdapter            Spotify tools (future)
  Agents                    Calendar tools (future)
       ▲
       └── any project connects to Veronica the same way
```

### MCPClient (`mcp_client/mcp_client.py`)
| Method | Purpose |
|---|---|
| `connect_all()` | Connects to all servers in config sequentially, logs failures without crashing |
| `_connect_server(config)` | Handles stdio (subprocess) or SSE (remote URL) transport |
| `list_tools(server_name?)` | Returns `{server_name: [Tool, ...]}` from one or all servers |
| `call_tool(server, tool, args)` | Calls a tool on a specific server, returns `result.content` |
| `disconnect()` | Tears down all sessions via `AsyncExitStack.aclose()` (LIFO order) |
| `run_coro(coro)` | Schedules any coroutine onto the client's persistent loop, blocks for result. Thread-safe. |
| `ensure_connected(name)` | Lazy reconnect: if no active session for `name`, connect now (same `_connect_server` path as startup). No-op if already connected |
| `connect_all_sync()` / `call_tool_sync()` / `list_tools_sync()` / `disconnect_sync()` / `ensure_connected_sync()` | Sync wrappers around the above, for sync callers (CLI, graph nodes, background threads) |

**Persistent event loop (critical, don't remove):** MCP's SSE/stdio transports use `anyio` task
groups bound to the event loop that opened them. Originally `container.init_mcp()` was called via
`asyncio.run(...)`, which closes its loop the moment `init_mcp()` returns — so the SSE session
was already half-dead before the first later `call_tool()` from a different loop (e.g. a health
checker's own `asyncio.new_event_loop()`) touched it, producing
`"generator didn't stop after athrow()"` / cancel-scope errors on teardown.

Fix: `MCPClient` now owns one persistent background event loop, lazily started on first use
(`_ensure_loop()`) via a daemon thread running `loop.run_forever()` for the app's whole lifetime.
`run_coro()` is the single chokepoint everything routes through
(`asyncio.run_coroutine_threadsafe(coro, self._loop).result()`) — connect, every tool call, and
disconnect all execute on that same loop, so anyio's task groups never see a loop mismatch.
**Any new code that needs to call an MCP tool from sync code must go through `call_tool_sync()`
(or `run_coro()` for other async MCP client calls) — never spin up a separate `asyncio.run()` or
new event loop to talk to `MCPClient`.**

**Dead session eviction:** `call_tool` now calls `await self.ensure_connected(server_name)` before
every call (cheap — just a dict-membership check, not a live ping, so it doesn't violate the
no-ping-before-call stance below), and evicts the session (`self._sessions.pop(server_name, None)`)
if the call itself raises. So killing Veronica mid-conversation fails the next call once, then
self-heals on the call after that once Veronica's back up — no Karen restart needed. Previously a
session that connected then died stayed in `_sessions` forever, since `ensure_connected` only
checked "is there *any* entry," not "is it still alive."

### MCPServerConfig fields
| Field | Type | Notes |
|---|---|---|
| `name` | str | Used as key in sessions dict and tool name prefix |
| `transport` | str | `"stdio"` or `"sse"` |
| `command` | list[str] | stdio only — `command[0]` is executable, `command[1:]` are args |
| `url` | str | SSE only — remote endpoint |
| `api_key` | str | SSE only — sent as `Authorization: Bearer <key>` header on the SSE connection |

### Veronica authentication
- Key lives in `.env` as `VERONICA_API_KEY` → loaded in `settings.py` → injected into the
  veronica `MCPServerConfig` by `container.init_mcp()` (logs a warning if unset) → sent as
  `Authorization: Bearer ...` by `_connect_server` in `mcp_client.py`
- The key is **never** put in `config.yaml` (committed to git) — only settings/env

### Tool Adapter (`mcp_client/mcp_tool_adapter.py`)
- `_build_args_schema(input_schema)` — builds Pydantic model dynamically from MCP JSON Schema,
  **with the real types** (string/integer/number/boolean/array/object; anything else → `Any`)
  and the server's defaults. Before Step 25 every argument was `str`: the LLM was told
  `max_results` is a string, and an integer argument was rejected before reaching Veronica
- Optional arguments the LLM leaves out are dropped before the call (`_present`), so the
  server applies its own default
- `_wrap_tool(server_name, tool, client)` — wraps into `StructuredTool` with `coroutine=_run`
- `build_langchain_tools(client)` — entry point, returns flat `list[StructuredTool]` for all servers
- Tool names: `{server_name}__{tool_name}` e.g. `veronica__search_threads`

### config.yaml entry
```yaml
mcp_servers:
  - name: veronica
    transport: sse
    url: "http://localhost:8200/sse"
```
(A stale `mcp_health_check:` block may still exist in config.yaml — nothing reads it, safe to delete.)

### No background health polling (design decision, Step 12)
- A `MCPHealthChecker` daemon thread (60s ping poll + cache) existed briefly and was **removed**
- Rationale: Karen is a *client* in a growing ecosystem (more MCP servers and more clients
  coming) — if every client heartbeats every server you get an N×M polling mesh; health
  monitoring belongs to the infrastructure layer, not to each consumer
- Client posture instead: ping live when the user *asks* (`MCPStatusAgent`), handle failure
  when *acting* (tool call errors become LLM-readable ToolMessages), otherwise stay silent
- No ping-before-call either — that's a time-of-check/time-of-use race; the call itself is
  the freshest check
- If a future routing-level guardrail needs cheap cached status, rebuild the poller then
  (it was ~60 lines, `git log` has it)

### Veronica tools registered so far
Labels and groups for these live in `config.yaml: tool_policy` (see "Tool registry").
- `read_emails(max_results, query)` → Gmail search, `veronica__read_emails` (group email)
- `send_email(to, subject, body, cc="")` → Gmail send, `veronica__send_email` (group email,
  requires approval)
- `ping` → used by `MCPStatusAgent`'s live on-demand status check
- Spotify: `search_track`, `play`, `pause`, `next_track`, `add_to_queue`, `now_playing` →
  MusicAgent (all namespaced `veronica__*`)

---

## Known Issues / Pending Work
- **DB migrations**: No Alembic — schema changes require deleting `karen.db`
- **Duplicate Celery tasks**: On restart before reminder fires — harmless (is_done check). Fix: store `celery_task_id` column in DB (needs Alembic first)
- **API mode notification**: Webhook not yet implemented
- **Multi-turn reminder routing**: Short replies (e.g. "10 pm") may not route back to reminder agent correctly — fix: port `EmailAgent`'s `ask_node` + `ask_user` pattern to `ReminderAgent` (identical mechanics, CLI already handles the interrupts)
- **Veronica-genuinely-offline guardrail (deferred — "not clean architecture, later")**: if Veronica is down at startup, `EmailAgent`'s `tools` list is empty and `bind_tools([])` means the LLM has nothing to call — the prompt tells it to say email isn't connected, but that's an LLM-judgment instruction, not a hard guarantee. (Note: this is distinct from the *name-mismatch* bug that produced the same-looking Groq 400 error — that one's fixed, see Resolved section.) Per-agent health checks were rejected as leaking infrastructure into agents; design a routing-level or generic tool-availability solution instead
- **Event-driven interrupt hijack**: an unrelated message on a paused Discord/API thread gets consumed as the interrupt answer (confirm reads it as a decline — safe but surprising). Escape hatch ("cancel", or timeout) not designed yet
- **Production checkpointer still `InMemorySaver`**: discussed switching to a Redis-backed checkpointer (Redis is already running for Celery, so no new infra needed) — not yet implemented. Real cost: a Karen restart (including every CI/CD auto-redeploy) silently drops any in-flight interrupt (e.g. a pending email confirmation) or ReAct loop; the user's next reply just starts a fresh query instead of resuming. Long-term memory (Qdrant) is unaffected — this is purely in-flight graph state
- **Local-model latency**: Qwen3.5-9B on the RTX 4060 (Vulkan, Docker's bundled
  llama-server) generates at ~40 tok/s and reads prompts at ~900–1000 tok/s (an earlier
  "~32 tok/s" note was wrong). Measured with `evaluation/bench_routing.py`, thinking off: ~1 s
  from query to reply for router + supervisor/conversation, plus ~0.25 s background memory
  extraction. Levers: merge router into
  supervisor (one fewer call), shorter prompts, llama-server prompt caching
  (works through checkpoints + `--cache-ram`, see Step 28; `--cache-reuse` does nothing on a
  hybrid model), and memory extraction competing with the next turn for the same
  model. An official llama.cpp CUDA build would likely be faster than the Vulkan one
- **`langgraph_service.py`**: empty placeholder
- **`checkpoint.py`**: production path raises `NotImplementedError`
- **`state["reminder"]`**: legacy field, unused — can be removed
- **Deploy time**: ~30 min due to VM rebuilding Docker image — fix is GCR image registry (deferred)
- **Celery for reminders**: currently using threading fallback scheduler; migrate to full Celery ETA scheduling with Redis when Redis is set up locally
- **New Veronica tools need a `tool_policy` entry** to join an agent's group — an unlisted MCP
  tool gets its server's name as its group (`veronica`), risk `high`, and no agent binds it.
  Give it a group and an honest risk there
- **Continuous inbox monitoring**: not built — would be a background poller + cache (like the
  removed `MCPHealthChecker` was), not a graph node, since there's no user query to trigger on

### Resolved — MCP status check + EmailAgent (early session)
- ~~MCP agent routing~~ — `mcp_status` and `email` routes now wired end-to-end (router → supervisor → action_handler → dedicated node/subgraph)
- ~~MCP tools not bound to LLM~~ — `EmailAgent` binds `container.mcp_tools` (filtered) via `llm.bind_tools()`
- ~~`action_handler` only routes to `reminder_graph`~~ — now also routes `research`, `mcp_status`, `email`
- ~~Veronica not yet built~~ — connected via SSE at `http://localhost:8200/sse`, exposes `ping` and `send_emails`

### Resolved — interface unification, agent cleanup, voice, resilience (this session)
- ~~Interrupts only work in CLI mode~~ — `VirtualAssistant.run()` unification (Step 15); Discord/API get interrupt support for free
- ~~Malformed `config` in Discord/API~~ — both now use `{"configurable": {...}}` via `assistant.run()`, not hand-rolled
- ~~Duplicated ReAct plumbing~~ — `AgentBase` (Step 16)
- ~~Voice input never wired~~ — `Listen()` now the CLI's actual input source (Step 17)
- ~~`Groq.speech_to_text()` hardcoded webm~~ — defaults to WAV, matching `speech_recognition`'s actual output
- ~~CLI crash on any tool error~~ — per-query try/except (Step 18)
- ~~API leaked raw exception text to callers~~ — generic message + server-side logging (Step 18)
