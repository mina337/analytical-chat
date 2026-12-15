## Project

analytical-chat (Atlas) is a site-selection and location-analytics agent for Mexico City. Business users ask
questions in natural language ("where should Starbucks open in Roma Norte?") and get answers backed by tools:
a learned brand-location model, a Huff market-share model, robustness checks and read-only SQL over INEGI data.

## Codebase

- `regions/` — one TOML file per region (`cdmx.toml`, `dfw.toml`): store folder, area column names, distance scale,
  wording. Mexico City is the calibration point (distance_scale = 1); never change its numbers without `make eval`
- `siteagent/` — the Python package, organised by role:
  - data: `region.py` (loads a region), `build.py` (Mexico City raw → store, and the `--region` dispatcher),
    `build_dfw.py` (Dallas–Fort Worth raw → store), `build_sites.py` (shared site-grid helpers for non-retail use cases)
    with one builder per region (`build_sites_dfw.py`, `build_sites_cdmx.py`),
    `store.py` (loads the store), `geo.py` (distance, text helpers)
  - analysis: `areas.py`, `features.py`, `brand_dna.py`, `huff.py`, `profiles.py`, `ranking.py`, `engine.py` (facade);
    non-retail use cases: `usecases.py` (loads `usecases/*.toml`), `suitability.py` (scoring, gates, robustness),
    `site_patterns.py` (learned fit to existing warehouses / data centers)
  - agent: `tool_specs.py` (JSON schemas), `tools.py` (dispatcher), `usecase_tools.py` (warehouse / data-center tools),
    `tool_result.py`, `agent.py` (LLM loop), `planner.py` (offline router), `answers.py`
  - presentation: `map_layers.py`, `charts.py`, `deck.py`, `report.py`
- `app.py` — Streamlit UI (map + chat); styles in `assets/app.css`
- `evals/` — golden questions with independent ground truth (`golden_<region>.py` for regions other than Mexico City,
  `golden_cdmx_sites.py` for Mexico City's use cases, `raw_layers.py` for truth read from the raw downloads)
- `usecases/` — one TOML file per non-retail use case (criteria, weights, gates; `[regions.<key>]` replaces them for a
  region); changing one changes results: rerun evals
- `scripts/fetch_dfw.py` — downloads DFW's public inputs into `data/raw/dfw` (`make fetch-dfw`), incl.
  `fetch_dfw_infrastructure.py` (Overture infrastructure, PeeringDB, BTS, FEMA); `scripts/fetch_cdmx_sites.py`
  downloads Mexico City's use-case layers into `data/raw/infrastructure` (`make fetch-cdmx-sites`)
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

- Always end by verifying your work with `make lint` and `make eval` (must stay 12/12), `make eval-sites` (Mexico City
  use cases, 11/11), and `make eval REGION=dfw` once the DFW store is built
