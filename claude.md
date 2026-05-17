# Karen — Claude Working Notes

## Project Overview
Karen is a LangGraph-based personal virtual assistant with voice support, RAG, and dual-layer memory.
It supports multiple LLM backends (Groq API or local HuggingFace models) and multiple personas (Karen, Friday, Eve).

---

## Project Structure

```
Karen/
├── main.py                         # Entry point
├── settings.py                     # Global config constants (GROQ_MODEL added)
├── config.yaml                     # Runtime config (paths, thresholds, agents list)
├── utils.py                        # Shared utilities
│
├── core/
│   ├── assistant.py                # VirtualAssistant: builds and runs the LangGraph
│   └── container.py                # AppContainer: DI container, calls init_db() on startup
│
├── orchestrator/               # *** PRIMARY FOCUS FOR MULTI-AGENT WORK ***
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
├── background_worker/              # ThreadWorker for non-blocking background tasks
├── modules/
│   ├── response_module.py          # Speaker (TTS)
│   └── speech_recognition_module.py
├── tools/                          # Agent-callable tools
│   ├── reminder_tools.py           # create_reminder (@tool, stores due_at as DateTime)
│   ├── system_tools.py             # Time, Date, BatteryLevel
│   └── browser_tools.py            # Google, Youtube, StackOverflow
├── embedding_engine/               # Embedding utilities
├── database/
│   ├── database.py                 # SQLAlchemy engine, SessionLocal, init_db()
│   ├── models.py                   # Reminder model (due_at DateTime)
│   └── create_db.py                # Manual one-time script (superseded by init_db())
├── session_store/                  # Session persistence
├── interface/
│   ├── cli/
│   │   └── cli_controller.py       # CLIInterface: runs graph, prints state["response"]
│   ├── discord/
│   └── api/
└── docs/                           # Documentation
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
**Note:** After tools run, we go to `finalize_node` (NOT back to agent). This prevents the LLM
from looping — it reads the ToolMessage result directly and sets `state["response"]`.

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
| `tool` | `reminder-extract` | Extract reminder JSON from query (legacy, not used in ReAct flow) |
| `memory-extraction` | `semantic-memory-extraction` | Extract memorable facts from exchange |

### create_chat_model() — provider-independent LLM factory
- Lives in `llm/llm_service.py`
- Returns a `BaseChatModel` (LangChain interface)
- Used by `ReminderAgent` for tool-calling via `llm.bind_tools()`
- Groq: returns `ChatGroq(model=GROQ_MODEL)`
- Local: raises `NotImplementedError` (local models don't support tool calling yet)

### Reminder Tool (`tools/reminder_tools.py`)
- `@tool` decorated, works with LangChain `ToolNode`
- Params: `title`, `description`, `due_time`, `due_date` (optional, defaults to today)
- Internally parses `due_date + due_time` → single `datetime` via `dateutil.parser.parse`
- Stores as `due_at: DateTime` in DB — proper datetime, not freeform strings

### Database (`database/`)
- `init_db()` called on startup from `container.py` — tables auto-created, no manual script needed
- `Reminder` model fields: `id`, `title`, `description`, `due_at` (DateTime), `is_done`, `created_at`
- **No migrations tool yet** — schema changes still require deleting `karen.db` (Alembic is the fix, deferred)

### Memory Architecture
- **Short-term**: `memory_engine.short_term_memory` — recent exchanges, sliding window
- **Long-term episodic**: `memory_engine.add_to_episodic_memory()` — every exchange persisted
- **Long-term semantic**: background task via `thread_worker` — extracts facts from exchanges

### CLI (`interface/cli/cli_controller.py`)
- Captures graph result: `result = self.graph.invoke(...)`
- Prints `result.get("response")` if present
- Graph config: `{"configurable": {"thread_id": "session-001"}}`

---

## Multi-Agent Refactor Plan

### Step 1 — Stable Graph Structure ✅ DONE
- Replaced two-step `gate_intent` + `intent_classifier` with single `router_node` (one LLM call)
- `route` field in state: `"conversation" | "reminder" | "general_action"`
- Wired `build_reminder_graph()` into `build_action_handler_graph()`
- Removed invalid `configurable=["thread_id"]` from `StateGraph` constructors
- Added `reminder` field to state

### Step 2 — Split Nodes into Agent Classes ✅ DONE
- `nodes.py` retired, replaced by `orchestrator/agents/`
- `RouterAgent`, `ConversationAgent`, `ReminderAgent`, `SupervisorAgent`
- `GraphBuilder` takes all four agents

### Step 3 — Supervisor Node ✅ DONE
- `SupervisorAgent` reads agents list from `config.yaml` (single source of truth)
- Routes to specific agent name after router classifies as "action"
- Agents defined in `config.yaml` under `agents:` key with `name` + `description`

### Step 4 — Tool Use + ReAct Loop ✅ DONE
- `create_reminder` as `@tool`, integrated with LangChain `ToolNode`
- `ReminderAgent` uses `BaseChatModel.bind_tools()` — provider independent
- `create_chat_model()` factory in `llm_service.py`
- ReAct graph: `agent → tools → finalize → END` (no loop-back to avoid infinite recursion)
- `finalize_node` reads `ToolMessage` result directly, sets `response`

### Step 5 — Production Checkpointer (TODO)
- Replace `InMemorySaver` with PostgreSQL or Redis-backed saver

---

## Known Issues / Pending Work
- **DB migrations**: No Alembic setup — schema changes require deleting `karen.db`. Fix: set up Alembic.
- **Background reminder checker**: `due_at` is stored correctly but nothing polls DB and fires notifications yet.
- **Multi-turn reminder routing**: If Karen asks "what time?" and user replies, the short reply (e.g. "10 pm") may not route correctly through router → supervisor back to reminder agent.
- **Local model tool calling**: `create_chat_model()` raises `NotImplementedError` for local models — tool use is Groq-only for now.
- **`langgraph_service.py`**: empty placeholder.
- **`checkpoint.py`**: production path raises `NotImplementedError`.
- **`action_handler`**: only routes to `reminder_graph`; `general_action` hits same path — needs conditional routing when more action types are added.
- **`state["reminder"]`**: legacy field kept in state but not used by ReAct flow — can be removed later.
