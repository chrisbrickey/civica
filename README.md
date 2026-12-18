# Civica

Civica is an LLM-enabled learning coach that prepares users for the [civics exam required for French naturalization](https://www.immigration.interieur.gouv.fr/documentation/guides-textes-et-brochures/lexamen-civique-pour-demande-de-naturalisation-ou-de-reintegration-dans-nationalite-francaise.html) with a focus on **memory-aware agents** and **self-improvement loops**. A planner agent decides the next coaching step: teach a lesson, quiz the learner, or steer towards themes the learner needs most. It remembers weak themes and recurring misconceptions across sessions.

Civica draws content and cites sources exclusively from the official study materials published by le Ministère de l'Intérieur, captured and embedded by Civica's ingestion pipeline. A critic pass rejects any question the source text does not support to avoid reliance on freeform LLM knowledge.

<p align="center">
  <img src="docs/images/civica-coaching-screenshot.jpeg" alt="Civica coaching page showing a lesson followed by a comprehension check" width="600">
</p>


_A note on motivation: My primary reason for building Civica was to work on agentic memory and self-improvement. Civica's ideal use case is preparation across the entire embedded corpus. So, although it uses RAG, my focus on this project is not the optimization of chunk embedding and retrieval. See [Luminary RAG app](https://github.com/chrisbrickey/luminary) for RAG optimization techniques including a custom evaluation harness._

## MVP Features

- **Memory-aware agents:** remembers weak themes and recurring misconceptions
- **Autonomous coaching:** custom planning agent and harness determines the next action, balancing user requests with the goal of covering the five official themes
- **Grounded lessons:** uses RAG in conjunction with LLMs to generate content grounded in the official study material with sources cited
- **Quizzes and comprehension checks:** asks LLM-generated questions to the user on request or on its own initiative, including a critic pass to ensure adherence to corpus
- **Mock exam mode:** mirrors the official format (40 Q, 45-min timer, 80% pass, per-theme weighting) and reports pass/fail plus per-theme scores
- **Self-improvement reflection loop:** updates its own artifacts from measured learner outcomes to improve quality of explanations and questions posed


## Usage
Public url under construction. 
To run on your local machine, see [Dev Guide](docs/DEVELOPMENT.md) for setup instructions, testing regimes, and development tips.

**1. Create account and sign in**

- A welcome pane displays usage tips. The **?** icon re-displays this information.
- Sessions can last for up to 14 days. Your study history and coaching memory persist across sessions.

**2. Learn**

- Ask for a lesson or a quiz in your own words. Ask follow-up questions. These engage the autonomous planner.
- Lessons will include a comprehensive check question to measure your retention.
- Alternatively, click the **Teach me** and **Quiz me** buttons for faster generation. These trigger fixed paths that retrieve content from sections you have not yet been show, then from your weakest sections.
- Submitting an answer to a quiz or comprehension check updates your mastery by theme. A wrong answer displays the correct option and its explanation.

**3. Monitor progress**

Click the **Mastery** chart icon to display your progress against each theme.

<img src="docs/images/civica-mastery-screenshot.jpeg" alt="Civica mastery page showing progress cards for each exam theme" width="600">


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
           ├─ teach_me (fast, fixed path) ───────► fixed_finish ────────┐
           ├─ quiz_me  (fast, fixed path) ───────► fixed_finish ────────┤
           │                                                            │
           ├─ message ────────────────────► planner loop (below) ───────┤
           │                                                            │
           │                                                            ▼
           └─ answer ─► score_answer ─► update_mastery ─────────► memory_writer ─► END
                           │                                            ▲
                           └─ expired or already answered ──────────────┘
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
  ├── docs/                     # developer guide, design docs, specs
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
  │     ├── reflection/         # what learner has been shown to determine what to draw from next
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


## Reference Material

- [Dev Guide](docs/DEVELOPMENT.md) for setup, testing, and database management
- [docs/](docs) for planning documentation and domain knowledge
- [French Nationality Procedures](https://www.immigration.interieur.gouv.fr/devenir-francais/procedures-dacces-a-nationalite-francaise)

_NB: Civica's MVP uses embeddings of the official study materials in conjunction with LLMs to develop questions and answers. Use of the official `liste des questions de connaissance` (list of knowledge questions) is deferred to post-MVP due to lack of an official answer key._
