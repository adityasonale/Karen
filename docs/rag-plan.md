# Personal knowledge (RAG + personal data) — plan

Goal: Karen answers questions about the owner's own notes and data (workout routine, finances,
todos, plans), and changes them safely. A production-grade base that later work builds on.

Work through the steps in order, one at a time. Each step ends with its checks passing; then the
step moves to `docs/history.md` as one bullet and is deleted here.

---

## Principles (decided)

- **Two sources of truth, the index is neither.**
  - Notes, routines, plans: an Obsidian vault (plain Markdown + YAML frontmatter), under git.
  - Records you count or sum (transactions, workout sets, todos): SQLite (`data/karen.db`), with
    Alembic migrations. SQL does the math, never the LLM.
  - Qdrant is a derived index: deleting it and re-syncing from the vault must give the same result.
- **Structured data goes through tools, not embeddings.** Questions about notes use search, and
  questions about records use query tools.
- **Writes are small and targeted, atomic, and undoable.** One tool = one small change. Every vault
  write is a git commit. Bulk rewrites and deletes are `high` risk and need confirmation.
- **Access is enforced in code.** Each chunk and record carries an access level, and retrieval
  filters by the speaker's relationship. A prompt rule is not a boundary.
- **Measure before tuning.** The golden eval set comes before any change to models or retrieval.

## Vault conventions (decided, step 1)

- The vault is `D:/Vault` (`config.local.yaml: vault.path`), a git repo of its own. Karen reads
  it on the laptop only for now (D1).
- Folders by domain: `fitness/`, `finance/`, `plans/`, `notes/`, `me/`.
- Frontmatter: `type`, `tags`, and `access: owner | family | public`. A missing or unknown
  `access` means `owner`. (Per-folder defaults were left out until something needs them.)
- Karen never writes outside the vault or to non-`.md` files.

## Open decisions (each one is settled at the step that needs it)

| # | Decision | Needed by | Recommendation |
|---|---|---|---|
| D1 | Where Karen reads personal data | — | **Decided:** laptop only for now. |
| D2 | Vault location and sync to the phone | — | **Decided:** `D:/Vault`. Phone sync is still open: Obsidian Sync, Syncthing or git. |
| D3 | Todos: SQLite rows or Markdown tasks | Step 6 | SQLite + a generated read-only `Todos.md` |
| D4 | Embedding model for documents; whether memory moves to it too | Step 4 | Decide from eval numbers (candidates: bge-m3, Qwen3-Embedding-0.6B) |
| D5 | How "owner-only" is expressed for tools (finance) | Step 3 | An `access` level on `ToolSpec`, checked by the gate |

---

## Step 3 — Retrieval and the search tool

- One Qdrant Query API call: dense + sparse prefetch fused with RRF, then the cross-encoder
  reranker. (Today: two queries fused in Python, the old retriever interface kept in step 2.)
- An access filter built from `state["speaker"]["relationship"]`: owner sees all, family sees
  `family` and `public`, guest sees `public`. Settle D5 here.
- The "no match" decision uses the reranker score instead of the cosine threshold.
- Results carry citations (`path#heading`), and the output stays wrapped as untrusted.
- Each search shows up in Argus as its own trace step: query, filter, candidates, reranker scores.

**Done when:** tests show a family or guest speaker never gets an `owner` chunk; answers cite
sources; the trace is visible in Argus.

## Step 4 — Evaluation, then the embedding model

- A golden retrieval set of 30–50 real questions over the vault, each with its expected
  path(s) and heading(s), including some no-answer questions.
- Metrics: recall@5, MRR, and no-answer precision (how often Karen correctly finds nothing),
  recorded as a baseline.
- Try the candidate embedding models (D4). Swap only if the numbers improve. If memory stays on
  MiniLM, documents get their own embedder in `container.py`.
- Add document questions to the agent bench (an existing backlog item): does the loop call the
  right tool?

**Done when:** baseline and candidate numbers are recorded in `evaluation/results`; the chosen
model is in config; the bench has document cases.

## Step 5 — Note tools and the write path

- Read: `list_notes(folder)`, `read_note(path)`.
- Write: `create_note`, `append_to_note`, `update_section(path, heading)`, `set_frontmatter`.
  `medium` risk; rewriting or deleting a whole note is `high`.
- Every write: path check (inside the vault, `.md` only), atomic write (temp file + rename),
  git commit with a message saying what changed, and an immediate reindex of that file.
- A file watcher (`watchdog`, debounced) reindexes edits made in Obsidian or arriving through sync.

**Done when:** a write through Karen shows up in `git log` and is searchable right after; an edit
in Obsidian is reindexed within seconds; path traversal and non-vault paths are refused with an
error the model can act on.

## Step 6 — Todos

- Settle D3. Table `todos(id, title, notes, due, priority, status, created_at, done_at)` via Alembic.
- Tools: `add_todo`, `list_todos(filter)`, `complete_todo`, `update_todo`, `delete_todo` (`high`).
- Generate `Todos.md` in the vault after each change, so it's visible in Obsidian (read-only).

**Done when:** tool tests pass; bench cases ("add…", "what's pending this week", "mark X done") pass.

## Step 7 — Workouts

- The routine stays a vault note. The log goes in SQLite: `workout_sessions`, `workout_sets`
  (exercise, weight, reps, rpe), plus `body_metrics`.
- Tools: `log_workout`, `workout_history(exercise, range)`, `personal_records`.

**Done when:** tool tests pass; "what did I bench last week" and "PR on squat" come from SQL.

## Step 8 — Finance

- Tables: `transactions(date, amount, currency, category, merchant, note, account)`, and
  `budgets(category, month, limit)`.
- Tools: `add_transaction`, `list_transactions`, `spending_summary(range, group_by)`,
  `budget_status`. All of them are owner-only (D5).
- Later: importing bank CSV exports.

**Done when:** tool tests pass; totals match a hand-computed sample; family and guest speakers
are refused.

## Step 9 — Backups and operations

- A nightly SQLite backup (SQLite's online backup API) via Celery beat, keeping N copies.
- Vault git push to a private remote, or rely on the chosen sync (D2) plus local git.
- Karen's status reports index health: chunk count, last sync, files pending.

**Done when:** restoring from a backup works; index status is shown on request.

---

## Later (only when eval numbers ask for it)

Query rewriting (already deferred in the backlog), summary or parent-document indexes,
multi-hop retrieval, bank-statement import, and syncing the vault to the VM (D1).
