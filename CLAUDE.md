## Project

analytical-chat (Atlas) is a site-selection and location-analytics agent for Mexico City. Business users ask
questions in natural language ("where should Starbucks open in Roma Norte?") and get answers backed by tools:
a learned brand-location model, a Huff market-share model, robustness checks and read-only SQL over INEGI data.

## Codebase

- `siteagent/` — the Python package, organised by role:
  - data: `build.py` (raw → store), `store.py` (loads the store), `geo.py` (distance, text helpers)
  - analysis: `areas.py`, `features.py`, `brand_dna.py`, `huff.py`, `profiles.py`, `ranking.py`, `engine.py` (facade)
  - agent: `tool_specs.py` (JSON schemas), `tools.py` (dispatcher), `agent.py` (LLM loop), `planner.py` (offline router), `answers.py`
  - presentation: `map_layers.py`, `charts.py`, `deck.py`, `report.py`
- `app.py` — Streamlit UI (map + chat); styles in `assets/app.css`
- `evals/` — golden questions with independent ground truth
- `RULES.md` — the agent's rules and metric definitions (also its system prompt)
- `legacy/` — the original 06000 prototype; not linted, not imported
- `data/` — raw inputs and the built store; never committed

## Coding Standards

Write simple, clean, self-explanatory, easy to read and intelligent code.

- Follow **SOLID principles** — single responsibility, depend on abstractions
- Place **high-level functions first** in each file, then private/helper functions below
- Write **small, focused functions** — each does one thing; extract early rather than inline
- Use **descriptive names** — code should read like prose; avoid abbreviations
- **Minimize comments** — only comment complex or ambiguous logic with short docstrings; never describe inputs/outputs
- Don't use comments to describe the code inline
- Put tunable numbers in named module-level constants

## Behaviour that must not drift

- Every number the agent states comes from a tool. Tools never raise; errors return as data.
- Changing scoring, Huff or Brand DNA logic changes results: rerun `make eval` and say what moved and why.
- `run_sql` stays read-only.

## Testing, Linting

- Always end by verifying your work with `make lint` and `make eval` (must stay 12/12)
