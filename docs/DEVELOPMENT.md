# Civica Dev Guide

- [Setup](#setup)
- [Development](#development)
- [Datastores](#datastores)
- [Graph Internals](#graph-internals)

## Setup
Follow these steps to run the app on your local machine.

### 1. Install prerequisites

- Docker Desktop (or another OCI runtime such as [OrbStack](https://orbstack.dev)): Install once per machine. Verify with `docker --version`.
- `uv` package manager: Install via `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`.

### 2. Clone the repo

```bash
git clone <repo-url>
cd civica
```

### 3. Install dependencies

```bash
uv sync
```
Reads `pyproject.toml` and `uv.lock`, creates `.venv/`, and installs runtime + dev dependencies pinned to the versions in the lockfile.

### 4. Set environment variables

Copy `.env.example` to `.env` and insert your API keys.
- `ANTHROPIC_API_KEY` (required at runtime): Go to console.anthropic.com to obtain a new key.
- `OPENAI_API_KEY` (required for one-time embedding): Go to platform.openai.com to obtain a new key.
- `CIVICA_SESSION_SECRET` (required to run the web app): Signs the browser's login cookie. Generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Changing it signs every user out, but their coaching memories remain intact.
- `CIVICA_USER_AGENT` (optional): Identifies your traffic to the ministry site during ingestion. Please set this to a string that identifies your fork (especially if you make adjustments to the ingestion pipeline) so that requests you initiate are attributed correctly.

_Note: `DATABASE_URL` and `TEST_DATABASE_URL` are already correct for the default Docker setup._

### 5. Stand up database

**A. Create container and databases**
```bash
docker compose up -d
```
- Starts the `civica-postgres` container (pgvector/pgvector:pg16) in the background from `docker-compose.yml`, exposed at `localhost:5432`.
- On first boot, creates the `civica` (development) and `civica_test` (test) databases. See [Postgres](#postgres).

**B. Apply the database schema**
```bash
uv run python -m civica.scripts.migrate
```
- Enables the vector extension and applies `src/civica/db/schema.sql` to the development database.
- Safe to rerun at any time. See [Schema changes](#postgres).
- The test database is migrated by the test suite, not by this command.

### 6. Ingest the corpus
`data/` is git-ignored so every developer must ingest and normalize the corpus.

**A. Capture the official study materials**
```bash
uv run python -m civica.scripts.capture_thematic_sheets     # persists HTML to data/raw/thematic_sheets/
```
- Scrapes the ministry's [Fiches par thématiques](https://formation-civique.interieur.gouv.fr/fiches-par-thematiques/) using the site's sitemap as source of truth (250+ pages).
- Executes a second phase that searches all encountered links to catch discrepancies in the actual structure vs the sitemap (in case the sitemap is stale).
- Rate-limited to ~1 request/second. Expect the full run to take 5-10 minutes. Logs print to terminal for progress monitoring.
- Idempotent: Safe to rerun any time to refresh. Pages whose bytes have not changed on the server are not rewritten. _NB: The sessionID is often captured in the HTML, which will trigger a rewrite of the captured HTML even if the french content is unchanged._

**B. Transform the corpus (raw HTML -> normalized JSON)**
```bash
uv run python -m civica.scripts.normalize_thematic_sheets   # persists JSON to data/corpus/thematic_sheets/
```
- Skips and logs intermediate index/listing pages (theme roots, subtheme card listings).
- Flattens nested subtheme paths into the page slug with `__` (e.g., `laicite/histoire-de-la-laicite` -> `laicite__histoire-de-la-laicite`).
- Theme directory names are ASCII-normalized (the on-disk `vivre-dans-la-societe-française` maps to the canonical slug `vivre-dans-la-societe-francaise`).
- Output is deterministic (stable key order, UTF-8, no BOM, trailing newline) so re-running produces byte-identical files. Idempotent: Safe to rerun on newly ingested raw HTML.
- Cross-checks the resulting JSON against the raw HTML to ensure no critical information is dropped.

**C. Chunk and embed the corpus (normalized JSON -> pgvector)**
```bash
uv run python -m civica.scripts.ingest_corpus               # chunk + embed -> content_chunks table
```
- Splits each section into chunks of roughly 800 characters each (100 character overlap), prefixed with the page title and section heading so short chunks keep their retrieval context.
- Idempotent and incremental: Chunks already present in the table are skipped so re-running embeds only new or changed content. It also prunes rows whose source disappeared compared to the previous ingestion.
- Embeds chunks with OpenAI `text-embedding-3-large` (3072 dimensions) and upserts them into the `content_chunks` table, keyed by a sha256 hash of the embedding model identity plus the chunk text. Therefore, switching embedding models triggers re-embedding of the whole corpus.
- Requires `OPENAI_API_KEY` in `.env`. As of 2026, it costs less than 1 USD to perform a full embedding run of the entire corpus from scratch.

### 7. Launch the web app locally

```bash
uv run python -m civica.ui.app

uv run python -m civica.ui.app --dev    # adds a developer panel beside each interaction with metadata and trace info
```


## Development

### Run the test suite

**Run standard test suite (fast, no network calls)**
```bash
uv run pytest       # excludes external tests
```
- The suite runs in parallel across 8 workers by default. See [Test database](#test-database) for how workers keep from sharing database state.
- Type checking runs as one pytest test (`tests/unit/test_typecheck.py`), so `uv run pytest` fails if `mypy --strict` reports any errors.

**Run external tests (network calls confirm API contract)**
```bash
uv run pytest -m external -n0
```
- Pass `-n0` so external tests run serially and share one API rate limit and quota.

**Run one test serially (debugging, `pdb`)**
```bash
uv run pytest -n0 tests/path/to/test_file.py::test_name
```

**Run type checking only**
```bash
uv run mypy src
```

**Automatically clean up unused variables and imports**
```bash
uv run autoflake --in-place --recursive --remove-all-unused-imports --remove-unused-variables --ignore-init-module-imports src tests
```

### Token measurement
```bash
uv run python -m civica.scripts.measure_tokens   # writes a per-call CSV under data/
```
Runs scripted turns through the real graph and records token use against each configured maximum. Makes real API calls. Costs roughly 1 euro as of 2026.


## Datastores

```text
 Docker: civica-postgres (pgvector/pgvector:pg16, localhost:5432)
 ┌──────────────────────────────────────────────────────────────────────┐
 │  civica (dev)                          civica_test (tests)           │
 │  ┌──────────────────────────────────┐  ┌──────────────────────────┐  │
 │  │ public schema                    │  │ public: pooled tests     │  │
 │  │  Civica tables (schema.sql)      │  │ test_<uuid>: one per     │  │
 │  │   owner: civica.scripts.migrate  │  │  db_schema test, dropped │  │
 │  │  LangGraph tables (setup())      │  │  on teardown             │  │
 │  │   owner: civica.memory           │  └──────────────────────────┘  │
 │  └──────────────────────────────────┘                                │
 └──────────────────────────────────────────────────────────────────────┘
 On disk, outside Postgres:
   data/raw/, data/corpus/   corpus files (git-ignored)
   .nicegui/                 browser sessions (git-ignored)
```

### Postgres
- One Postgres 16 server with pgvector runs in Docker (`docker-compose.yml`). On first boot (empty data volume), the init script (`docker/postgres/init/01-create-test-db.sql`) creates `civica_test` beside the default `civica` database. It does not run again while the volume exists.
- `DATABASE_URL` points at `civica` and `TEST_DATABASE_URL` at `civica_test`.

Schema is located at `src/civica/db/schema.sql`. LangGraph creates its own tables beside it.

| Table | Owner | Holds |
|-------|-------|-------|
| `users` | `schema.sql` | learner accounts |
| `content_chunks` | `schema.sql` | embedded corpus: each chunk's text, metadata, and pgvector embedding in one row, so a similarity search and a relational filter (such as theme) run in one query |
| `generated_questions` | `schema.sql` | persisted question bank |
| `rejected_questions` | `schema.sql` | append-only log of questions rejected by critic including metadata |
| `quiz_answers` | `schema.sql` | every scored answer |
| `planner_trace` | `schema.sql` | append-only log of each planner tool call and the halt reason per turn |
| `retrieval_gaps` | `schema.sql` | append-only log of theme and query for any empty retrievals |
| `displayed_sources` | `schema.sql` | append-only log of sections displayed to learner in lesson or quiz |
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` | LangGraph `PostgresSaver` (`src/civica/memory/checkpointer.py`) | short-term state of each coach conversation |
| `store` | LangGraph `PostgresStore` (`src/civica/memory/store.py`) | long-term learner memory, such as mistake episodes and session summaries |

- **Schema changes:** Every statement in `schema.sql` must be idempotent (`CREATE ... IF NOT EXISTS`), so `migrate` is safe to rerun and never drops columns or resets state. It never alters an existing table, so a change to one needs a hand-written idempotent step in `schema.sql`, such as `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`.
- **LangGraph tables** are created by `setup()` the first time the app uses each one, not during `migrate`. LangGraph also keeps its own `*_migrations` bookkeeping tables.
- **Connections:** `src/civica/db/pool.py` holds one shared pool per process (autocommit, dict rows, no prepared statements, as LangGraph requires). `src/civica/db/session.py` sets the optional-connection convention: a service function uses the connection it is given (tests, independent transactions), else checks one out from the pool.

#### Container management

**Check state**
```bash
docker --version                                                  # Which docker version?
docker compose ps                                                 # Is postgres running?
docker compose exec postgres psql -U civica -d civica -c '\dx'    # Which extensions installed (to confirm vector extension is installed)?
docker compose exec postgres psql -U civica -d civica -c '\dt'    # Which tables exist?
```

**Restart the container**
```bash
docker compose up -d
```
Use day-to-day after Docker was closed or the container was stopped. Existing data is kept.

**Stop/Delete the container**
```bash
docker compose down
```
Removes the container but keeps the named volume that holds the database files, so data survives until the next `up`.

**Wipe the database**
```bash
docker compose down -v                        # -v: also deletes the named volume (database files)
```

**Full reset of the database**
```bash
docker compose down -v                         # Stop container + delete volume (wipes DB files)
docker compose up -d                           # Fresh boot; init script re-runs to create the DBs
uv run python -m civica.scripts.migrate        # Re-apply schema to fresh DB
```

### Files on disk (git-ignored)
- `data/raw/` (captured HTML) and `data/corpus/` (normalized JSON): source files that `content_chunks` mirrors. See [step 6](#6-ingest-the-corpus).
- `.nicegui/`: sign-in state from NiceGUI's `app.storage.user`, tied to a browser cookie signed by `CIVICA_SESSION_SECRET`.

### Test database
- Integration tests redirect `DATABASE_URL` to `civica_test`, so they never touch the dev database.
- A test that uses the `db_schema` fixture runs in its own throwaway schema (`test_<uuid>`), dropped on teardown.
- Tests that go through the shared pool, such as `tests/integration/graph/test_graph.py`, use the `public` schema of `civica_test` and are kept on one worker so they do not collide.


## Graph Internals
See the [README](../README.md#learner-graph) for high level diagrams.

The learner graph is built in `src/civica/graph/graph.py`. `route_input` sends each turn to the entry node for its input kind.

Rules generally shared by the various paths:
- **Opener node:** each path starts with a node that only opens the turn (sets a new `turn_id` and clears per-turn fields). `TurnRunner` logs `turn_start` when that node finishes, so the id is in the logs before any database read or model call. The openers are listed in `_TURN_OPENERS` (`src/civica/ui/turns.py`).
- **Trace rows:** each coaching turn writes rows to `planner_trace`. Each step is one row, and the turn ends with exactly one terminal row that has a `halt_reason` and no tool.
- **End of turn:** every path, including answers, ends at `memory_writer`, which saves the session summary and the turn's token totals.

### Quick button nodes (deterministic, fast)

The **Teach me** and **Quiz me** buttons skip the planner model. Each runs a fixed sequence of nodes (`fixed_path.py`), so a turn makes only the explanation, quiz, and critic calls it needs.

```text
Quiz me:   START ─► quiz_me_open ─► quiz_me ────────────────────────────────────────────────► fixed_finish ─► memory_writer ─► END

Teach me:  START ─► teach_me_open ─► teach_me_pick ─┬─► teach_me_lesson ─┬─► teach_me_join ─► fixed_finish ─► memory_writer ─► END
                                                    └─► teach_me_check  ─┘                       ▲
                                                    │                                            │
                                                    └─ no passages found ────────────────────────┘
```

**Quiz me**
- `quiz_me_open` opens the turn.
- `quiz_me` picks the review theme (`suggest_review_theme`) and generates a 3-question quiz from picked sections: sections not yet shown to the learner first, then the weakest, else a corpus search. The question critic checks each question against the passages it was written from.

**Teach me**
- `teach_me_open` opens the turn.
- `teach_me_pick` picks the review theme and one section, then reads that section's passages. With no passages it records a retrieval gap and ends the turn with a short reply.
- `teach_me_lesson` and `teach_me_check` run in parallel from the same passages: one writes the lesson, the other writes a one-question comprehension check.
- `teach_me_join` combines them. With no lesson there is no check and the learner gets a short failure reply. A lesson stands even when its check failed.

**Shared**
- `fixed_finish` records the sections shown in `displayed_sources` and saves the turn as the previous exchange for the next turn.
- Trace rows use the step name as `tool_name` (`teach_me_pick`, `teach_me_lesson`, `teach_me_check`, or `quiz_me`), then one terminal row with `halt_reason=fixed_path`. The opener nodes write no trace row.

### Planner loop nodes

See the high-level diagram in the [Planner Loop](../README.md#planner-loop) section of the README.

A typed message runs the planner subgraph (`build_planner_graph` in `nodes.py`). The planner model decides which tools to call, so the number of model calls varies by turn.

- `start_turn` opens the turn. It clears the previous turn's messages, model call count, and outputs, and adds the learner's message.
- `planner_model` makes one model call. The system prompt and the previous exchange are added to the call but never stored in state. It routes on the response:
  - No tool calls: the response text is the reply, and the terminal trace row has `halt_reason=final_message`.
  - Tool calls on the last allowed model call (`MAX_PLANNER_STEPS` in `src/civica/graph/planner.py`): the turn halts with `max_steps` and goes to `fallback_lesson`.
  - Otherwise the calls go to `planner_tools`.
- `planner_tools` runs the requested tools (in parallel when one response asks for several). It writes one trace row per call before running it. A tool error (`ValueError` or `ToolException`) goes back to the model as an error message so it can try again.
- `fallback_lesson` serves a plain lesson on the review theme, using the theme name as the search query, and writes the terminal trace row with the halt reason (`max_steps` or `forbidden_write`).
- `finish_turn` does the same as `fixed_finish`: records the sections shown and saves the turn as the previous exchange.

**Planner tools** (names in `src/civica/graph/tool_names.py`)

| Tool | What it does |
|------|--------------|
| `suggest_review_theme` | Suggests the theme to review next: highest exam weight times missing mastery, then past mistakes |
| `read_learner_state` | Reads the learner's goal, mastery per theme, past mistakes, and last session summary |
| `retrieve_corpus` | Searches the embedded corpus for a theme and a query |
| `teach` | Writes a lesson on a focus topic, grounded in the corpus |
| `generate_quiz` | Generates quiz questions (from the lesson's sections if there is one, else picked sections, else a corpus search), checked by the critic |
| `record_outcome` | Writes a memory record for the learner |

**Write allowlist:** `record_outcome` may only write the memory kinds in `PLANNER_WRITE_ALLOWLIST` (`src/civica/memory/writer.py`): `mistake_episode` and `session_summary`. Any other kind is refused before the store is touched, and the turn halts with `forbidden_write`.

### Model and corpus calls

Each model call is tagged with its `ModelCaller` (`src/civica/llm/client.py`), which is how token usage is split by flow.

| Step (node or tool)| Corpus read | Model calls |
|------|-------------|-------------|
| `planner_model` (each step) | none | planner |
| `retrieve_corpus` tool | similarity search | none; results passed to subsequent step |
| `teach` tool | similarity search | explanation |
| `generate_quiz` tool | lesson's sections else picked sections else similarity search | quiz, then critic |
| `fallback_lesson` | similarity search on the theme name | explanation |
| `teach_me_pick` | section read (fetch entire section by id)| none; results passed to subsequent step |
| `teach_me_lesson` / `teach_me_check` | uses passages from `teach_me_pick` | explanation / quiz, then critic |
| `quiz_me` | picked sections, else similarity search | quiz, then critic |
| `score_answer`, `update_mastery`, `memory_writer` | none | none |
