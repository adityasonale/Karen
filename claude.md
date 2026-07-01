# Karen — Claude Working Notes

## Project Overview
Karen is a LangGraph-based personal virtual assistant with voice support, RAG, and dual-layer memory.
It supports multiple LLM backends (Groq API or local HuggingFace models) and multiple personas (Karen, Friday, Eve).

---

## Project Structure

```
Karen/
├── main.py                         # Entry point (--mode online/chat/api)
├── settings.py                     # Global config constants (KAREN_MODE set at runtime)
├── config.yaml                     # Runtime config (paths, thresholds, agents list, celery)
├── utils/
│   ├── __init__.py                 # Shared utilities (cosine_similarity, preprocess_response, etc.)
│   └── logger.py                   # Centralised logging — get_logger(__name__)
│
├── core/
│   ├── assistant.py                # VirtualAssistant: builds and runs the LangGraph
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
│       ├── router.py               # RouterAgent: binary LLM call → "conversation" or "action"
│       ├── supervisor.py           # SupervisorAgent: reads agents from config.yaml, routes to correct agent
│       ├── conversation.py         # ConversationAgent: hybrid RAG + memory + LLM + speak/return
│       └── reminder.py             # ReminderAgent: ReAct loop → create_reminder tool → finalize
│
├── llm/
│   ├── llm_client.py               # HTTP client → calls llm_server
│   ├── llm_server.py               # FastAPI server exposing /llm endpoint
│   ├── llm_service.py              # Factory: GroqService / LocalService + create_chat_model()
│   ├── local/
│   │   ├── chains.py               # LangChain RunnableSequence chains
│   │   └── custom_llm.py           # Custom HuggingFace LLM wrapper
│   ├── prompts/
│   │   ├── __init__.py             # KarenPrompts (local) + KarenProviderPrompts (Groq)
│   │   ├── _shared.py              # All shared prompts (router, supervisor, reminder, memory)
│   │   ├── _karen.py               # Professional, formal persona
│   │   ├── _friday.py              # Warm, proactive persona
│   │   └── _eve.py                 # Affectionate, expressive persona
│   └── providers/
│       ├── base.py                 # BaseLLMService abstract class
│       ├── groq.py                 # Groq API client (chat + whisper STT)
│       ├── groq_service.py         # BaseLLMService impl for Groq (handles tool request_type)
│       └── local_service.py        # BaseLLMService impl for local models
│
├── memory_engine/                  # Dual-layer memory (short-term + long-term semantic)
├── document_services/
│   ├── document_loader.py          # DocumentLoader: load/split docs + Qdrant collection indexing
│   └── hybrid_retriever.py         # HybridRetriever: BM25 + Qdrant fused via RRF
├── background_worker/
│   ├── thread_worker.py            # ThreadWorker for non-blocking in-process tasks
│   ├── worker.py                   # Celery app instance + config
│   ├── tasks.py                    # Celery tasks: extract_and_save_semantic_memory, fire_reminder
│   └── reminder_scheduler.py       # ReminderScheduler: fallback polling thread (60s interval)
├── modules/
│   ├── response_module.py          # Speaker (TTS) — prints + speaks
│   └── speech_recognition_module.py
├── tools/
│   ├── reminder_tools.py           # create_reminder (@tool, UTC datetime, schedules Celery task)
│   ├── system_tools.py             # Time, Date, BatteryLevel
│   └── browser_tools.py            # Google, Youtube, StackOverflow
├── mcp_client/
│   ├── __init__.py                 # Exports MCPClient, MCPServerConfig, build_langchain_tools
│   ├── mcp_client.py               # MCPClient: connects to MCP servers (stdio/SSE), calls tools
│   └── mcp_tool_adapter.py         # Converts MCP Tool objects → LangChain StructuredTools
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
[SupervisorAgent]  — reads agents from config.yaml → sets route to specific agent name
    ↓                         ↓
[conversation_graph]    [action_handler]
    ↓                         ↓
   END                  [reminder_graph]
                              ↓
                             END
```

### conversation_graph (subgraph)
```
similarity_search → generate_response → speak_response (online mode)
                                      → return_response (api mode)
```
`similarity_search` runs hybrid retrieval (BM25 + Qdrant via RRF) — see Hybrid RAG section.

### action_handler (subgraph)
```
reminder_graph  ← only action type wired in; extend with conditional routing for future actions
```

### reminder_graph (subgraph) — ReAct pattern
```
agent_node (LLM + tools) → should_continue → tools (ToolNode) → finalize_node → END
                                           → END (direct, if LLM asks for missing info)
```
**Note:** After tools run, go to `finalize_node` (NOT back to agent). Prevents infinite loop —
reads ToolMessage result directly and sets `state["response"]`.

---

## Key Design Details

### GraphState fields (`state.py`)
| Field | Type | Purpose |
|---|---|---|
| `query` | str | User input |
| `context` | str | Full hybrid search results |
| `content` | str | RAG content injected into LLM (empty if max score < threshold) |
| `response` | str | Final LLM response (printed by CLI) |
| `route` | Literal["conversation","action","reminder","general_action"] | Router/supervisor decision |
| `score_info` | List[Tuple[float, str]] | (cosine_similarity, text) pairs from semantic leg |
| `thread_id` | str | Session ID for checkpointing |
| `memory` | List[Tuple[str, str]] | Historical conversation |
| `reminder` | dict | Legacy field — kept in state, not actively used by ReAct flow |
| `messages` | Annotated[list[BaseMessage], add_messages] | ReAct message accumulator |

### LLM request_types (via `llm_client.get_llm_response`)
| request_type | request_name | Purpose |
|---|---|---|
| `query` | `conversation` | Standard chat, no context |
| `query-content` | `conversation` | Chat with RAG content injected |
| `intent` | `router` | Binary classification → conversation/action |
| `intent` | `supervisor` | Action classification → specific agent name |
| `tool` | `reminder-extract` | Extract reminder JSON (legacy, not used in ReAct flow) |
| `memory-extraction` | `semantic-memory-extraction` | Extract memorable facts from exchange |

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
- Single `QdrantClient(path="data/qdrant_db")` shared across `MemoryEngine` and document retrieval
- Single `EmbeddingServices` (MiniLM) shared across both to avoid loading the model twice
- Qdrant collections: `documents` (RAG), `episodic` (conversation history), `semantic` (extracted facts)

### create_chat_model() — provider-independent LLM factory
- Lives in `llm/llm_service.py`
- Returns a `BaseChatModel` (LangChain interface)
- Used by `ReminderAgent` for tool-calling via `llm.bind_tools()`
- Groq: returns `ChatGroq(model=GROQ_MODEL)`
- Local: raises `NotImplementedError` (local models don't support tool calling yet)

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

### Memory Architecture
- **Short-term**: `memory_engine.short_term_memory` — in-memory deque, sliding window of recent exchanges
- **Long-term episodic**: `QdrantVectorStore("episodic")` — every conversation exchange embedded and persisted
- **Long-term semantic**: `QdrantVectorStore("semantic")` — extracted facts from exchanges, written via background `thread_worker`
- Both long-term stores backed by **Qdrant** (local file-based at `data/qdrant_db/`)
- `FaissVectorStore` defined in `storage.py` but not active — kept for potential future use

### CLI (`interface/cli/cli_controller.py`)
- Captures graph result: `result = self.graph.invoke(...)`
- Conversation responses printed by `Speaker.speak()` — CLI stays silent
- Action responses (reminders etc.) always printed by CLI
- Graph config: `{"configurable": {"thread_id": "session-001"}}`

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

---

## Infrastructure & DevOps

### Docker
- Multi-service stack: `llm-server`, `karen`, `redis`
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
- LLM server port 8100 not exposed to host — only accessible internally by karen container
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

### MCPServerConfig fields
| Field | Type | Notes |
|---|---|---|
| `name` | str | Used as key in sessions dict and tool name prefix |
| `transport` | str | `"stdio"` or `"sse"` |
| `command` | list[str] | stdio only — `command[0]` is executable, `command[1:]` are args |
| `url` | str | SSE only — remote endpoint |

### Tool Adapter (`mcp_client/mcp_tool_adapter.py`)
- `_build_args_schema(input_schema)` — builds Pydantic model dynamically from MCP JSON Schema
- `_wrap_tool(server_name, tool, client)` — wraps into `StructuredTool` with `coroutine=_run`
- `build_langchain_tools(client)` — entry point, returns flat `list[StructuredTool]` for all servers
- Tool names: `{server_name}__{tool_name}` e.g. `veronica__search_threads`

### config.yaml entry
```yaml
mcp_servers:
  - name: veronica
    transport: sse
    url: "https://your-veronica-server.com/sse"
```

---

## Known Issues / Pending Work
- **DB migrations**: No Alembic — schema changes require deleting `karen.db`
- **Duplicate Celery tasks**: On restart before reminder fires — harmless (is_done check). Fix: store `celery_task_id` column in DB (needs Alembic first)
- **API mode notification**: Webhook not yet implemented
- **Multi-turn reminder routing**: Short replies (e.g. "10 pm") may not route back to reminder agent correctly
- **Local model tool calling**: `create_chat_model()` raises `NotImplementedError` for local models
- **`langgraph_service.py`**: empty placeholder
- **`checkpoint.py`**: production path raises `NotImplementedError`
- **`action_handler`**: only routes to `reminder_graph` — needs conditional routing for more action types
- **`state["reminder"]`**: legacy field, unused — can be removed
- **Deploy time**: ~30 min due to VM rebuilding Docker image — fix is GCR image registry (deferred)
- **Celery for reminders**: currently using threading fallback scheduler; migrate to full Celery ETA scheduling with Redis when Redis is set up locally
- **MCP agent routing**: `SupervisorAgent` not yet wired to route `mcp_action` — needs new route + MCPAgent (ReAct)
- **MCP tools not bound to LLM**: `container.mcp_tools` loaded but not yet passed to any agent's `llm.bind_tools()`
- **Veronica**: external MCP server not yet built — `mcp_servers: []` in config until ready
