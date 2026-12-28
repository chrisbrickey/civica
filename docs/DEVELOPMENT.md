# Civica Dev Guide

## Setup
Follow these steps to run the app on your local machine.

### 1. Install prerequisites

- Docker Desktop (or another OCI runtime such as [OrbStack](https://orbstack.dev)): Install once per machine. Verify with `docker --version`.
- `uv` package manager: Install via `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`.

### 2. Clone the repo

```
  git clone <repo-url>
  cd civica
```

### 3. Install dependencies

```
  uv sync
```
Reads `pyproject.toml` and `uv.lock`, creates `.venv/`, and installs runtime + dev dependencies pinned to the versions in the lockfile.

### 4. Set environment variables

Copy `.env.example` to `.env` and insert your API keys. 
- `ANTHROPIC_API_KEY` (required at runtime): Go to console.anthropic.com to obtain a new key.
- `OPENAI_API_KEY` (required for one-time embedding): Go to platform.openai.com to obtain a new key.
- `CIVICA_SESSION_SECRET` (required to run the web app): Generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`
- `CIVICA_USER_AGENT` (optional): Identifies your traffic to the ministry site during ingestion. Please set this to a string that identifies your fork (especially if you make adjustments to the ingestion pipeline) so that requests you initiate are attributed correctly.

_Notes: DATABASE_URL and TEST_DATABASE_URL variables are already populated and correct for the default docker setup. CIVICA_SESSION_SECRET signs the browser's login cookie for session management. Changing this secret will log out every user, but their coaching memories will remain intact._

### 5. Stand up database

**A. Create container and databases**
```
  docker compose up -d
```
- Starts the Postgres container by reading the recipe (`docker-compose.yml`). 
- Launches pgvector/pgvector:pg16 (Postgres 16 with the vector DB extension pre-installed) as a background container named `civica-postgres`.
- Exposes the container at `localhost:5432`. 
- On first boot (if the database files are empty), it also runs the init script, which creates two new databases: `civica` (development DB) and `civica_test` (test DB).

**B. Apply the database schema**
```
  uv run python -m civica.scripts.migrate
```
- Enables the vector extension of Postgres and executes the SQL migrations (`src/civica/db/schema.sql`) against the development database.
- Every statement in `schema.sql` should be idempotent (`CREATE ... IF NOT EXISTS`) so that this command is safe to run at any time.
  As long as the schema statements are idempotent, running the migration command will make sure that the tables exist and will create them only if they do not exist. It will not drop columns or reset state. 
- This command does not migrate the test database, which is migrated as a side effect of running the test suite.

### 6. Ingest the corpus
`data/` is git-ignored so every developer must ingest and normalize the corpus.

**A. Capture the official study materials**
```
  uv run python -m civica.scripts.capture_thematic_sheets     # persists HTML to data/raw/thematic_sheets/
```
- Scrapes the ministry's [Fiches par thématiques](https://formation-civique.interieur.gouv.fr/fiches-par-thematiques/) using the site's sitemap as source of truth (250+ pages).
- Executes a second phase that searches all encountered links to catch discrepancies in the actual structure vs the sitemap (in case the sitemap is stale).
- Rate-limited to ~1 request/second. Expect the full run to take 5-10 minutes. Logs print to terminal for progress monitoring.
- Idempotent: Safe to rerun any time to refresh. Pages whose bytes have not changed on the server are not rewritten. _NB: The sessionID is often captured in the HTML, which will trigger a rewrite of the captured HTML even if the french content is unchanged._


**B. Transform the corpus (raw HTML -> normalized JSON)**
```
  uv run python -m civica.scripts.normalize_thematic_sheets   # persists JSON to data/corpus/thematic_sheets/
```
- Skips and logs intermediate index/listing pages (theme roots, subtheme card listings).
- Flattens nested subtheme paths into the page slug with `__` (e.g., `laicite/histoire-de-la-laicite` -> `laicite__histoire-de-la-laicite`).
- Theme directory names are ASCII-normalized (the on-disk `vivre-dans-la-societe-française` maps to the canonical slug `vivre-dans-la-societe-francaise`).
- Output is deterministic (stable key order, UTF-8, no BOM, trailing newline) so re-running produces byte-identical files. Idempotent: Safe to rerun on newly ingested raw HTML.
- Cross-checks the resulting JSON against the raw HTML to ensure no critical information is dropped.


**C. Chunk and embed the corpus (normalized JSON -> pgvector)**
```
  uv run python -m civica.scripts.ingest_corpus               # chunk + embed -> content_chunks table
```
- Splits each section into chunks of roughly 800 characters each (100 character overlap), prefixed with the page title and section heading so short chunks keep their retrieval context.
- Idempotent and incremental: Chunks already present in the table are skipped so re-running embeds only new or changed content. It also prunes rows whose source disappeared compared to the previous ingestion.
- Embeds chunks with OpenAI `text-embedding-3-large` (3072 dimensions) and upserts them into the `content_chunks` table, keyed by a sha256 hash of the embedding model identity plus the chunk text. Therefore, switching embedding models triggers re-embedding of the whole corpus.
- Requires `OPENAI_API_KEY` in `.env`. As of 2026, it costs less than 1 USD to perform a full embedding run of the entire corpus from scratch.

### 7. Launch the web app locally

```
  uv run python -m civica.ui.app     

  uv run python -m civica.ui.app --dev    # adds a developer panel beside each interaction with metadata and trace info
```


## Development

### Run the test suite

**Run standard test suite (fast, no network calls)**
```
  uv run pytest       # excludes external tests
```
- The suite runs across 8 workers parallel by default. Each test gets its own Postgres schema so that workers do not share state.
- Type checking runs as one pytest test (`tests/unit/test_typecheck.py`), so `uv run pytest` fails if `mypy --strict` reports any errors.

**Run external tests (network calls confirm API contract)**
```
  uv run pytest -m external -n0
```
- Pass `-n0` so external tests run serially and share one API rate limit and quota.

**Run one test serially (debugging, `pdb`)**
```
  uv run pytest -n0 tests/path/to/test_file.py::test_name
```

**Run type checking only**
```
  uv run mypy src
```

**Automatically clean up unused variables and imports**
```
  uv run autoflake --in-place --recursive --remove-all-unused-imports --remove-unused-variables --ignore-init-module-imports src tests
```


### Token measurement
```
  uv run python -m civica.scripts.measure_tokens   # writes a per-call CSV under data/
```
Runs scripted turns through the real graph and records token use against each configured maximum. Makes real API calls. Costs roughly 1 euro as of 2026.


### Database and Container Management
The local postgres databases (development and test) are hosted via a docker container and exposed at `localhost:5432`.

**How to check state at any point**
```
  docker --version                                                  # Which docker version?
  docker compose ps                                                 # Is postgres running?
  docker compose exec postgres psql -U civica -d civica -c '\dx'    # Which extensions installed (to confirm vector extension is installed)?
  docker compose exec postgres psql -U civica -d civica -c '\dt'    # Which tables exist?
```


**Restart the container** 
```
  docker compose up -d
```
_After the databases are established locally, use this command day-to-day to restart the container if the user previously closed Docker or stopped/deleted the container.
This command reads and executes the container recipe (`docker-compose.yml`), which describes which containers should exist and how they should be setup. 
The init script (`docker/postgres/init/01-create-test-db.sql`) will not be triggered because the database files (aka data volume) are already populated - unless the user also deleted those previously._


**Stop/Delete the container**
```
  docker compose down
```
_This command does not delete the database files because Postgres data, which is also managed by Docker, is kept in a separate storage location (aka the 'named volume'). 
So the data itself survives the `docker compose down` command and will still be there the next time the user runs `docker compose up -d`._


**Wipe the database**
```
  docker compose down -v                        # -v: volumes too; Deletes the container AND the named volume (database files)
```


**Full reset of the database**
```
  docker compose down -v                         # Stop container + delete volume (wipes DB files)
  docker compose up -d                           # Fresh boot; init script re-runs to create the DBs
  uv run python -m civica.scripts.migrate        # Re-apply schema to fresh DB
```

### Postgres tables

Schema is located at `src/civica/db/schema.sql`.
- `users`
- `content_chunks`: embedded corpus
- `generated_questions`: persisted question bank
- `rejected_questions`: append-only log of questions rejected by critic including metadata
- `quiz_answers`: every scored answer
- `planner_trace`: append-only log of each planner tool call and the halt reason per turn
- `retrieval_gaps`: append-only log of theme and query for any empty retrievals
- `displayed_sources`: append-only log of sections displayed to learner in lesson or quiz


## Graph Internals
See the [README](../README.md#learner-graph) for high level diagrams.

The learner graph is built in `src/civica/graph/graph.py`. `route_input` sends each turn to the entry node for its input kind. 

Rules generally shared by the various paths:
- **Opener node:** each path starts with a node that only opens the turn (sets a new `turn_id` and clears per-turn fields). `TurnRunner` logs `turn_start` when that node finishes, so the id is in the logs before any database read or model call. The openers are listed in `_TURN_OPENERS` (`src/civica/ui/turns.py`).
- **Trace rows:** each coaching turn writes rows to `planner_trace`. Each step is one row, and the turn ends with exactly one terminal row that has a `halt_reason` and no tool.
- **End of turn:** every path, including answers, ends at `memory_writer`, which saves the session summary and the turn's token totals.

### Quick button nodes (deterministic, fast)

The **Teach me** and **Quiz me** buttons skip the planner model. Each runs a fixed sequence of nodes (`fixed_path.py`), so a turn makes only the explanation, quiz, and critic calls it needs.

```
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

See high-level diagram of planner loop in Learner Graph section of [README](README.md).

**Nodes Summary**
- `start_turn` clears the previous turn's messages and per-turn outputs, and resets the model call count.
- `planner_model` makes one model call and `planner_tools` runs the tools it asked for. The two repeat until the model sends a final message.
- A fallback lesson is served if the model still asks for tools on its last allowed call (`MAX_PLANNER_STEPS`), or if it tries to write outside the planner's allowlist.
- `finish_turn` records the sections shown and saves the turn as the previous exchange.

**Nodes Detail**
A typed message runs the planner subgraph (`build_planner_graph` in `nodes.py`). The planner model decides which tools to call, so the number of model calls varies by turn.

- `start_turn` opens the turn. It clears the previous turn's messages, model call count, and outputs, and adds the learner's message.
- `planner_model` makes one model call. The system prompt and the previous exchange are added to the call but never stored in state. It routes on the response:
  - No tool calls: the response text is the reply, and the terminal trace row has `halt_reason=final_message`.
  - Tool calls on the last allowed model call (`MAX_PLANNER_STEPS` in `src/civica/graph/planner.py`): the turn halts with `max_steps`.
  - Otherwise the calls go to `planner_tools`.
- `planner_tools` runs the requested tools (in parallel when one response asks for several). It writes one trace row per call before running it. A tool error (`ValueError` or `ToolException`) goes back to the model as an error message so it can try again.
- `fallback_lesson` serves a plain lesson on the review theme, using the theme name as the search query, and writes the terminal trace row with the halt reason (`max_steps` or `forbidden_write`).
- `finish_turn` records the sections shown in `displayed_sources` and saves the turn as the previous exchange.

**Planner tools** (names in `src/civica/graph/tool_names.py`)

| Tool | What it does |
|------|--------------|
| `suggest_review_theme` | Suggests the theme to review next: highest exam weight times missing mastery, then past mistakes |
| `read_learner_state` | Reads the learner's goal, mastery per theme, past mistakes, and last session summary |
| `retrieve_corpus` | Searches the embedded corpus for a theme and a query |
| `teach` | Writes a lesson on a focus topic, grounded in the corpus |
| `generate_quiz` | Generates quiz questions (from the lesson's sections if there is one, else picked sections, else a corpus search), checked by the critic |
| `record_outcome` | Writes a memory record for the learner |

**Write allowlist:** `record_outcome` may only write the memory kinds in `PLANNER_WRITE_ALLOWLIST` (`src/civica/memory/writer.py`): `mistake_episode` and `session_summary`. Any other kind is refused before the store is touched, and the turn halts with `forbidden_write` and serves the fallback lesson.

### Model and corpus calls

Each model call is tagged with its `ModelCaller` (`src/civica/llm/client.py`), which is how token usage is split by flow.

| Step (node or tool)| Corpus read | Model calls |
|------|-------------|-------------|
| `planner_model` (each step) | none | planner |
| `retrieve_corpus` tool | similarity search | none; results passed to subseqent step |
| `teach` tool | similarity search | explanation |
| `generate_quiz` tool | lesson's sections else picked sections else similarity search | quiz, then critic |
| `fallback_lesson` | similarity search on the theme name | explanation |
| `teach_me_pick` | section read (fetch entire section by id)| none; results passed to subseqent step |
| `teach_me_lesson` / `teach_me_check` | uses passages from `teach_me_pick` | explanation / quiz, then critic |
| `quiz_me` | picked sections, else similarity search | quiz, then critic |
| `score_answer`, `update_mastery`, `memory_writer` | none | none |
