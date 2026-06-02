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
├── utils.py                        # Shared utilities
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
│       ├── conversation.py         # ConversationAgent: RAG + memory + LLM + speak/return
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
├── document_services/              # DocumentLoader + vector store creation/loading
├── background_worker/
│   ├── thread_worker.py            # ThreadWorker for non-blocking in-process tasks
│   ├── worker.py                   # Celery app instance + config
│   └── tasks.py                    # Celery tasks: extract_and_save_semantic_memory, fire_reminder
├── modules/
│   ├── response_module.py          # Speaker (TTS) — prints + speaks
│   └── speech_recognition_module.py
├── tools/
│   ├── reminder_tools.py           # create_reminder (@tool, UTC datetime, schedules Celery task)
│   ├── system_tools.py             # Time, Date, BatteryLevel
│   └── browser_tools.py            # Google, Youtube, StackOverflow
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
| `context` | str | Full vector search results |
| `content` | str | Filtered RAG content above similarity threshold |
| `response` | str | Final LLM response (printed by CLI) |
| `route` | Literal["conversation","action","reminder","general_action"] | Router/supervisor decision |
| `score_info` | List[Tuple[float, str]] | (cosine_similarity, text) pairs |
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
- **`fire_reminder` task** (`tasks.py`) — fires at `due_at`, reads mode from Redis, notifies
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
- **Short-term**: `memory_engine.short_term_memory` — recent exchanges, sliding window
- **Long-term episodic**: `memory_engine.add_to_episodic_memory()` — every exchange persisted
- **Long-term semantic**: background task via `thread_worker` — extracts facts from exchanges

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

### Step 6 — Production Checkpointer (TODO)
- Replace `InMemorySaver` with PostgreSQL or Redis-backed saver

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
