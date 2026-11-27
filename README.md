# Civica

Civica is an agentic learning coach that helps a user study for the [civics exam required for French naturalization](https://www.immigration.interieur.gouv.fr/documentation/guides-textes-et-brochures/lexamen-civique-pour-demande-de-naturalisation-ou-de-reintegration-dans-nationalite-francaise.html).
Civica includes a bespoke ingestion pipeline and guardrails to ground lessons in the official study materials published by le Ministère de l'Intérieur.
It does not rely on freeform LLM knowledge.

My primary reason for building Civica is to work on **memory-aware agents** and **self-improvement loops** that adapt to individual users and improve over time,
as opposed to optimization of chunk embedding and retrieval. See [Luminary RAG app](https://github.com/chrisbrickey/luminary) for such optimization techniques including a custom evaluation harness.

## MVP Features

- **Memory-aware coaching:** remembers weak themes and recurring misconceptions
- **Autonomous coaching guided by theme:** uses an LLM planner to decides on the next action, ensuring coverage of the five official themes
- **Quizzes:** the coach gives LLM-generated questions on request or on its own initiative, using the official French thematic content as source with explanations grounded in the official study material
- **Mock exam mode:** mirrors the official format (40 Q, 45-min timer, 80% pass, per-theme weighting) and reports pass/fail plus per-theme scores
- **Grounded question quality:** a corpus-grounded critic pass rejects ungrounded or ambiguous questions before a learner sees them
- **Self-improvement reflection loop:** updates its own artifacts from measured learner outcomes to improve quality of explanations and questions posed 

### Examples

| User types                             | Civica responds with                                                                                         |
|----------------------------------------|--------------------------------------------------------------------------------------------------------------|
| "Teach me something I need to know" | a short, corpus-grounded lesson on one of the official themes of the exam, followed by a check-in question     |
| "Teach me about the Republic's values" | a short, corpus-grounded lesson on *Principes et valeurs de la République, followed by a check-in question      |
| "Give me a quiz"                       | an LLM-generated multiple-choice question drawn from the theme most in need of review                        |
| "Start a mock exam"                    | a 40-question, 45-minute mock mirroring the official theme weighting; reports pass/fail and per-theme scores |

_NB: MVP uses embeddings of the official study materials in conjunction with an LLM to develop questions and answers. Use of the official `liste des questions de connaissance` (list of knowledge questions) is deferred to post-MVP due to lack of an official answer key._

## Architecture

```
                                      ┌───────┐
                                      │  UI   │
                                      └───┬───┘
                  ┌───────────────────────┼─────────────────────────┐
                  │ LangGraph         ┌───▼───┐                     │
                  │                   │ route │                     │
                  │                   └───┬───┘                     │
                  │         coach         │       mock exam         │
                  │      (autonomous)     │    (deterministic)      │
                  │           ┌───────────┴───────────┐             │
                  │           │                       │             │
┌────────────┐    │    ┌──────▼──────┐        ┌───────▼───────┐     │
│   corpus   │────►    │ planner LLM │        │   mock_exam   │     │
│ (pgvector) │    │    └───┬─────▲───┘        └───────┬───────┘     │
└────────────┘    │   call │     │ result             │             │
   content        │    ┌───▼─────┴───┐                │             │
  retrieval       │    │    tools    │                │             │
                  │    └──────┬──────┘                │             │
                  │           └───────────┬───────────┘             │
                  │              ┌────────▼────────┐                │
                  │              │  memory_writer  │                │
                  │              └────────┬────────┘                │
                  └───────────────────────┼─────────────────────────┘                
                                          │ 
                              ┌───────────▼────────────┐          ┌────────────────────────────────────┐
                              │   memory and progress  ◄──────────►         self-improvement           │
                              │   (PGStore + PGSaver)  │          │ (explanation and question quality) │
                              └────────────────────────┘          └────────────────────────────────────┘

```


### Learner Graph

Every turn enters through `route_input` and every path ends at `memory_writer`, which persists a summary of the turn. 

```
START ─► route_input
           │
           ├─ message ──────► planner loop (below) ───────────┐
           │                                                  ▼
           └─ answer ─► score_answer ─► update_mastery ─► memory_writer ─► END
                           │                                  ▲
                           └─ expired or already answered ────┘
```

- `answer` is an input from the learner that demonstrates mastery of some piece of content, for example when the user selects an option for a quiz question.
- `mastery` is the share of a theme's sections in which the learner has earned credit, weighted by section size.
- In the case of quizzes and knowledge checks, scoring the learner's answers is synchronous without LLM assist because the correct answer and explanations were previously generated with the questions themselves.
- Learners are free to skip a question and redirect the coach*. That will result in zero impact to their scores and mastery levels for that section of content.

_*Decision against using LangGraph's `interrupt` convention for redirects during a quiz or knowledge check: In civica, user responses to questions result in a new turn tagged `answer`, rather than resuming a LangGraph `interrupt`. This is an intentional decision to ensure that learners are free to skip a question and move on. A new turn handles such a learner redirect like any other turn and always finishes at `memory_writer` with persistence and logging. LangGraph's `interrupt`, which encapsulates both a question and an answer in a single turn, pauses waiting for a learner's response. If we used it here and the learner chose to redirect after being asked a question, that would leave a turn unfinished (no persistence)._

### Planner Loop

`start_turn` clears the previous turn's messages and step count.
`planner_model` makes one model call and `planner_tools` runs the tools it asked for. The two repeat until the model sends a final message. 
A fallback lesson will be served if `MAX_PLANNER_STEPS` is exceeded or if there is a write outside the planner's allowlist.

```
                           ┌─────────────────┐   tool call    ┌───────────────┐
 enter ─► start_turn ─────►│  planner_model  ├───────────────►│ planner_tools │
                           │                 │◄───────────────┤               │
                           └───┬─────────┬───┘    result      └───────┬───────┘
                               │         │ MAX_PLANNER_STEPS          │ forbidden write
                 final message │         ▼                            ▼
                               │    ┌─────────────────────────────────────┐
                               │    │           fallback_lesson           │
                               │    └──────────────────┬──────────────────┘
                               ▼                       ▼
                             exit                    exit
```
The planner loop is built from `LangGraph` nodes rather than custom Python to ensure:
- Progress is checkpointed after every tool step so that a crash can resume mid-turn.
- Each step can be streamed to the UI as it happens.
- Each step is visible in LangGraph tooling.
- The graph could pause before a tool runs (`interrupt`) if human-in-the-loop approval is required for future features.


### Technology

| Major Dependencies   | Purpose                                          |
|----------------------|--------------------------------------------------|
| uv                   | python package + venv manager                    |
| python (3.12)        | runtime                                          |
| docker (compose v2)  | container runtime for local databases            |
| pgvector             | vector similarity search (Postgres extension)    |
| psycopg[binary,pool] | postgres driver + connection pool                |
| langchain            | integration with various LLM providers           |
| langgraph            | graph orchestration (short and long-term memory) |
| pydantic             | data validation                                  |
| bcrypt               | user auth                                        |
| nicegui              | web UI and sessions                              |
| pytest               | test suite                                       |


## Setup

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


## Usage

### Web UI

**1. Launch the web app locally**
```
  uv run python -m civica.ui.app          
  uv run python -m civica.ui.app --dev    # adds a developer panel beside each coach response with tool calls, token counts, etc.
```

**2. Create account and sign in**

- Sessions can last for up to 14 days. Your study history and coaching memory persist across sessions.
- A window displays with some tips on how to use Civica. The **?** icon re-displays this information.

**3. Learn**

- Ask for a lesson or a quiz in your own words. **Teach me** and **Quiz me** buttons are shortcuts for those requests.
- Submitting an answer to a quiz or knowledge check question updates your mastery by theme. A wrong answer displays the correct option and its explanation.

**4. Monitor progress**

- Click the **Mastery** chart icon to display your progress against each theme.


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

### Token measurement
```
  uv run python -m civica.scripts.measure_tokens   # writes a per-call CSV under data/
```
Runs scripted turns through the real graph and records token use against each configured maximum. Makes real API calls. Costs roughly 1 euro as of 2026.


### Project structure

```
civica/
  ├── data/                     # git-ignored
  │     ├── raw/                # captured HTML from the ministry site
  │     └── corpus/             # normalized JSON ready for ingestion
  │
  ├── docker/postgres/init/     # SQL migration scripts
  ├── docker-compose.yml        # Postgres+pgvector container recipe
  │
  ├── docs/                     # design docs and plans
  │
  ├── src/civica/               # application package
  │     ├── assessment/         # quiz and mock exam generation and scoring
  │     ├── db/                 # connection pool and schema migration
  │     ├── domain/             # official exam constants and core data models
  │     ├── embeddings/         # embedding client shared by ingestion and retrieval
  │     ├── explanation/        # corpus-grounded explanations
  │     ├── graph/              # orchestrates each coaching turn
  │     ├── ingestion/          # corpus chunking and persistence into pgvector
  │     ├── llm/                # chat-model factory shared by generation engines
  │     ├── memory/             # orchestration of short and long-term memory
  │     ├── progress/           # tracks learner history for scoring and review
  │     ├── retrieval/          # semantic search over the embedded corpus
  │     ├── scripts/            # offline operations intended for single use
  │     ├── ui/                 # web app and its view models
  │     └── users/              # user authentication and registration rules
  │
  └── tests/                    
        ├── integration/        # integration tests*
        └── unit/               # dependency-free tests that are confined to a single class
```
_*Any tests that make a network call (e.g., to confirm service contracts) are tagged with `@pytest.mark.external` annotation and are excluded from the default run._

#### Postgres tables 

Schema is located at `src/civica/db/schema.sql`.
- `users`
- `content_chunks`: embedded corpus
- `generated_questions`: persisted question bank
- `rejected_questions`: append-only log of questions rejected by critic including metadata
- `quiz_answers`: every scored answer
- `planner_trace`: append-only log of each planner tool call and the halt reason per turn
- `retrieval_gaps`: append-only log of theme and query for any empty retrievals


### Reference Material
- [docs/](docs) for planning documentation, domain knowledge
- [French Nationality Procedures](https://www.immigration.interieur.gouv.fr/devenir-francais/procedures-dacces-a-nationalite-francaise)
