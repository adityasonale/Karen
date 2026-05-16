# Karen — Claude Working Notes

## Project Overview
Karen is a LangGraph-based personal virtual assistant with voice support, RAG, and dual-layer memory.
It supports multiple LLM backends (Groq API or local HuggingFace models) and multiple personas (Karen, Friday, Eve).

---

## Project Structure

```
Karen/
├── main.py                         # Entry point
├── settings.py                     # Global config constants
├── config.yaml                     # Runtime config (paths, thresholds, etc.)
├── utils.py                        # Shared utilities
│
├── core/
│   ├── assistant.py                # VirtualAssistant: builds and runs the LangGraph
│   └── container.py                # AppContainer: DI container, initializes all shared resources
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
│       ├── router.py               # RouterAgent: single LLM call → route classification
│       ├── supervisor.py           # SupervisorAgent: delegates to correct subgraph (skeleton for future orchestration)
│       ├── conversation.py         # ConversationAgent: RAG + memory + LLM + speak/return
│       └── reminder.py             # ReminderAgent: extract + save reminder
│
├── llm/
│   ├── llm_client.py               # HTTP client → calls llm_server
│   ├── llm_server.py               # FastAPI server exposing /llm endpoint
│   ├── llm_service.py              # Factory: creates GroqService or LocalService
│   ├── local/
│   │   ├── chains.py               # LangChain RunnableSequence chains
│   │   └── custom_llm.py           # Custom HuggingFace LLM wrapper
│   ├── prompts/
│   │   ├── __init__.py             # KarenPrompts (local) + KarenProviderPrompts (Groq)
│   │   ├── _shared.py              # Reminder extraction, intent gate, memory extraction prompts
│   │   ├── _karen.py               # Professional, formal persona
│   │   ├── _friday.py              # Warm, proactive persona
│   │   └── _eve.py                 # Affectionate, expressive persona
│   └── providers/
│       ├── base.py                 # BaseLLMService abstract class
│       ├── groq.py                 # Groq API client (chat + whisper STT)
│       ├── groq_service.py         # BaseLLMService impl for Groq
│       └── local_service.py        # BaseLLMService impl for local models
│
├── memory_engine/                  # Dual-layer memory (short-term + long-term semantic)
├── document_services/              # DocumentLoader + vector store creation/loading
├── background_worker/              # ThreadWorker for non-blocking background tasks
├── modules/
│   ├── response_module.py          # Speaker (TTS)
│   └── speech_recognition_module.py
├── tools/                          # Agent-callable tools
│   ├── reminder_tools.py           # create_reminder
│   ├── system_tools.py             # Time, Date, BatteryLevel
│   └── browser_tools.py            # Google, Youtube, StackOverflow
├── embedding_engine/               # Embedding utilities
├── database/                       # DB layer
├── session_store/                  # Session persistence
├── interface/                      # UI/interface layer
└── docs/                           # Documentation
```

---

## LangGraph Architecture (Current)

### Main Graph Flow
```
User Query
    ↓
[RouterAgent]      — binary LLM call → "conversation" or "action" (never changes)
    ↓
[SupervisorAgent]  — if "action": classifies which agent handles it (reads from config.yaml)
    ↓                    ↓                    ↓
[conversation_graph] [action_handler]     [action_handler]
    ↓                       ↓
   END               [reminder_graph]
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

### reminder_graph (subgraph)
```
extract_reminder → save_reminder → END
```

---

## Key Design Details

### GraphState fields (`state.py`)
| Field | Type | Purpose |
|---|---|---|
| `query` | str | User input |
| `context` | str | Full vector search results |
| `content` | str | Filtered RAG content above similarity threshold |
| `response` | str | Final LLM response |
| `route` | Literal["conversation","reminder","general_action"] | Single-step router decision |
| `score_info` | List[Tuple[float, str]] | (cosine_similarity, text) pairs |
| `thread_id` | str | Session ID for checkpointing |
| `memory` | List[Tuple[str, str]] | Historical conversation |
| `reminder` | dict | Extracted reminder JSON (title, description, date, time) |

### LLM request_types (via `llm_client.get_llm_response`)
| request_type | request_name | Purpose |
|---|---|---|
| `query` | `conversation` | Standard chat, no context |
| `query-content` | `conversation` | Chat with RAG content injected |
| `intent` | `router` | Single-step route classification → conversation/reminder/general_action |
| `query` | `reminder-extraction` | Extract reminder JSON from query |

### Memory Architecture
- **Short-term**: `memory_engine.short_term_memory` — recent exchanges, sliding window
- **Long-term episodic**: `memory_engine.add_to_episodic_memory()` — every exchange persisted
- **Long-term semantic**: background task via `thread_worker` — extracts facts from exchanges

---

## Multi-Agent Refactor Plan

### Step 1 — Stable Graph Structure ✅ DONE
- Replaced two-step `gate_intent` + `intent_classifier` with single `router_node` (one LLM call)
- `route` field in state: `"conversation" | "reminder" | "general_action"`
- Wired `build_reminder_graph()` into `build_action_handler_graph()`
- Fixed `reminder_extraction_node` tuple bug → now calls `get_llm_response`
- Fixed `save_reminder_node` → now calls `create_reminder()`
- Removed invalid `configurable=["thread_id"]` from `StateGraph` constructors
- Added `reminder` field to state (no longer overloads `content`)
- Added router prompt (`karenRouter`) and `get_router_prompt()` to all providers

### Step 2 — Split Nodes into Agent Classes ✅ DONE
- `nodes.py` retired, replaced by `orchestrator/agents/`
- `RouterAgent(memory_engine)` — owns router_node
- `ConversationAgent(vector_store, memory_engine, speaker, similarity_threshold, thread_worker)` — owns similarity_search, llm_chain, speak, return_response
- `ReminderAgent()` — owns reminder_extraction, save_reminder
- `GraphBuilder` now takes three agents instead of monolithic `Nodes`
- `core/assistant.py` updated to construct and wire the three agents

### Step 3 — Add Supervisor Node
- Replace lambda conditional edge with a real supervisor node
- Supervisor can route to N agents as system grows

### Step 4 — Add Tool Use
- `@tool`-decorated functions per agent
- ReminderAgent gets `create_reminder`, ConversationAgent gets `search_documents`

### Step 5 — Production Checkpointer
- Replace `InMemorySaver` with PostgreSQL or Redis-backed saver

---

## Known Issues / Stubs
- `langgraph_service.py`: empty file — **placeholder**
- `checkpoint.py`: production path raises `NotImplementedError` — **TODO**
- `action_handler`: currently only routes to `reminder_graph`; `general_action` hits same path — needs conditional routing when more action types are added
