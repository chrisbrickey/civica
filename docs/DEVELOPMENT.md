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
