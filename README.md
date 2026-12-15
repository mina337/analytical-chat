# Atlas – site-selection agent for Mexico City

Ask it where a brand should open, what drives a brand's locations, where the untapped pockets are,
or what happens to your stores if a competitor opens on a given corner. It works for **any area of CDMX**
(postal code, colonia, alcaldía, landmark or `lat,lon,radius`) and **any brand it can find in DENUE**
(22 today: Starbucks, Cielito Querido, Oxxo, 7-Eleven, Farmacias del Ahorro, Domino's, Smart Fit…).

```bash
git clone https://github.com/mina337/analytical-chat && cd analytical-chat
make setup        # pip install -e ".[llm,dev]"
make data         # build data/store from data/raw and train the 22 brand models (~10 min)
make app          # map + chat UI; works offline, add a key in config.toml for LLM reasoning
make eval         # 12 golden questions + invariants (12/12 pass)
make lint         # ruff check + format check
```
Data is not in git. Put the raw files in `data/raw/` before `make data`: `denue_09_csv.zip`,
`ageb_mza_urbana_09_cpv2020_csv.zip`, and optionally `osm_06000.json` and `osm_streets_06000.json`.
`docs/HANDOFF.md` describes how they were fetched. For LLM reasoning, copy `config.example.toml` to
`config.toml` (git-ignored) and set `provider`, `model` and `api_key` — `openai` covers any OpenAI-compatible API
via `base_url` (Gemini, Groq, Ollama…).

## Regions: Mexico City and Dallas–Fort Worth

Atlas runs one region at a time. Each region is a file in `regions/` that names its data folder, its area columns
(alcaldía / colonia / CP, or county / city / ZIP), a distance scale and the agent's wording. The code reads distances
through the region: Mexico City's walking distances are the calibration point (scale 1), DFW uses 5× because people drive.

```bash
make fetch-dfw              # download DFW's public inputs into data/raw/dfw (needs open internet)
make data REGION=dfw        # build data/store_dfw (incl. the site grid) and train its brand and use-case models
make eval REGION=dfw        # DFW golden questions
make app                    # Region switch in the sidebar; ?region=dfw in the link opens DFW directly
```
DFW data: Overture Maps places (businesses and brands), Census 2020 blocks (residents), ACS 5-year block groups
(schooling, cars, internet, income), LEHD LODES 8 (jobs by work block). Only regions whose store is built appear in the
switch; `[region]` in `config.toml` sets the default and the list.

### More use cases on the same data (DFW): warehouses and data centers

Besides retail, DFW ranks sites for three non-retail use cases, each a file in `usecases/` (criteria, weights, hard
gates, pick spacing): **last-mile delivery station**, **regional distribution center** and **data center**. They all
score the same *site grid*: one H3 res-8 hexagon (~0.8 km²) per row over the 11 counties, empty land included, with:

| Layer | Source | Used by |
|---|---|---|
| Households within a 20-min drive, logistics workers within 30 min, warehouse jobs | Census 2020, ACS, LEHD LODES | warehouses |
| Freeway exits, ≥138 kV substations and lines, industrial land, major airports | Overture Maps infrastructure & land use (OSM-derived) | all |
| Rail intermodal terminals (BNSF Alliance, UP Wilmer, UP Mesquite, KCS Wylie) | BTS NTAD | warehouses |
| Data centers and internet exchange facilities | PeeringDB + places named as data centers | data center |
| 1%-annual-chance flood zones; tornado/hail/wind and flood frequency | FEMA NFHL; FEMA National Risk Index | all |

Each use case also learns where such sites already are (hexagons with 250+ warehouse jobs; hexagons with a known data
center), validated by leaving one county out (spatial-CV AUC ≈ 0.96 and 0.97), and uses that fit as one criterion.
Tools: `rank_locations`, `explain_location`, `compare_locations`, `use_case_criteria`; SQL tables `sites` and
`infrastructure`. A new use case is a new TOML file. Not measured: land price, zoning, grid capacity / ERCOT queue,
fibre routes, real drive times.

### The same use cases in Mexico City

Mexico City has the same three use cases on its own site grid (1,767 hexagons over the 16 alcaldías), built from the
same store as the retail model plus Mexico City's public layers. Its rules live in `[regions.cdmx]` of each use-case
file, because the city is denser, slower to drive and exposed to different hazards:

| Layer | Source |
|---|---|
| Households within 20 min (at 25 km/h), employed residents within 30 min | Censo 2020 blocks |
| Freight trucking, courier and warehousing jobs (SCIAN 484, 492, 493) | DENUE |
| Freeway exits, ≥138 kV substations and lines, the airport, freight rail yards, industrial land, parks and forest | Overture Maps infrastructure, land use and land cover |
| Data centers and internet exchanges | PeeringDB + DENUE businesses named as data centers |
| Geotechnical zone (hills / transition / lakebed), subsidence, street flooding, hail and electrical-storm days | Atlas de Riesgos de la CDMX |

Mexico City-specific rules: data centers must sit off the soft lakebed (seismic amplification) and gain points for
firm ground; parks, reserves, campuses and forest are not buildable; street flooding replaces the FEMA flood zone. The
warehouse pattern back-tests at AUC 0.87; the city has too few known data centers (8 hexagons) to learn one, so the
data-center score drops that criterion and says so.

```bash
make fetch-cdmx-sites                                   # Overture, PeeringDB, Atlas de Riesgos → data/raw/infrastructure
.venv-app/bin/python -m siteagent.build --region cdmx --sites-only
make eval-sites                                         # Mexico City use-case questions (11/11), checked against the raw files
```

In the app, **Site-selection use case** in the sidebar switches between the retail brand lens and the three use cases;
each use case shows its own criterion weights as sliders and its hard rules.

A shareable static page shows every use case of every city with a site grid, in the map-examples format: a city switch
(Mexico City | Dallas–Fort Worth) and a use-case switch (all four side by side, coffee shop, last-mile station,
distribution center, data center). `#cdmx/data_center` in the link opens that view.

```bash
make demo-use-cases               # docs/demo/use_cases.html (tool results go to data/demo/<region>/)
make deploy-page SPACE=<username>/<space-name> PAGE=docs/demo/use_cases.html
```

## Data chat: ask anything, get a dashboard (generic)

`datachat_app.py` is a general chat over the data layer. It is not tied to site selection. Users ask anything,
from a one-line count ("how many pharmacies are in 06700?") to "build me a dashboard on where the economy is
concentrated". The agent explores with read-only SQL and then **generates the dashboard on the fly as
[A2UI](https://a2ui.org) v1.0 messages**.

```bash
make datachat                     # chat on the left, live dashboard canvas on the right
make eval-datachat                # invariants + golden questions (75/75 offline)
python -m datachat overview businesses -o overview.html          # story dashboard of any table, no LLM
python -m datachat render docs/demo/story_spec_commute.json -o commute.html
```

**How it works**
- **Any data**: every Parquet/CSV/JSON file in `[data] dir` becomes a read-only DuckDB view. Point it at another
  folder and it works on that data.
- **Context as files** (borrowed from [nao](https://github.com/getnao/nao)): `context/semantic.toml` holds table and
  column meanings, hints, and cleaning views (it repairs the census's broken accents, for example). `context/RULES.md`
  holds the agent's rules, including how to tell a dashboard as a story.
- **Dashboards as A2UI**: the agent sends rows of components (KPI, chart, table, map, insight), each with its own SQL.
  `datachat/a2ui.py` runs the queries and emits `createSurface → updateComponents → updateDataModel`. The components
  form a flat adjacency list, and data binds by JSON pointer. The custom catalog is in `datachat/a2ui_catalog.json`.
- **Every number is bound**: insight text says `${/kpi/core_jobs|percent}`, never "36.2%". An unresolved binding,
  a failed query or a missing column comes back to the agent as an error to fix, never as a wrong number.
- **Story structure**: the title states the answer, then a KPI strip, a hero chart with its insight, breakdowns, and
  closing notes (what it means, what the data can't see, what to ask next).
- **Offline fallback**: with no API key, `datachat/autodash.py` profiles a table and builds the same story
  structure from it. It picks the dimension, measure, time and location columns itself.
- **Renderers** read only the A2UI messages: Streamlit in the app, and a self-contained HTML page for sharing
  (Plotly embedded, works offline). The "A2UI stream" tab shows the raw messages.

**Questions lead, scores explain themselves**
- A dashboard's `question` (the user's words, filled in automatically) is its main header; the title answers it below.
- Any component can carry `explain`: the formula, each term with its weight, a worked example whose numbers are bound
  to the data, and how to read the scale. `render_dashboard` warns whenever a score-like value (score, index, rating,
  fit, probability…) is shown without one, and the agent's rules require it, so this works for any score, not a list.

**Saved stories**
- Under a dashboard, **💾 Save story** keeps its recipe in `context/stories/<id>.json`: the spec (named queries,
  components, bound text) and the setup steps it needed (zones, travel times, method runs). Saving the same story
  again adds a version.
- **Open on today's data** (sidebar), the `refresh_story` tool ("refresh the Starbucks story") or
  `python -m datachat refresh --all -o out/` replays the recipe. Numbers in text are bound to queries, so prose, KPIs
  and charts update together with no LLM rewrite, and each refresh reports which KPIs changed since the last one.
  The command exits non-zero when a story breaks, so it can run on a schedule.

**Remember what worked**
- 👍 under an answer saves the question with the SQL that succeeded (run_sql and the dashboard's queries) to
  `context/query_memory.jsonl`, versioned with the rest of the context. The sidebar lists them, with 🗑 to forget one.
- For a new question the up to 3 most similar confirmed answers (word overlap, accent- and case-insensitive) go into the
  agent's prompt as worked examples to adapt; the chat shows which were used. Only a person confirms; the agent never does.
- `make eval-datachat` re-runs every remembered SQL, so a schema change that breaks one shows up.

**Context on demand (for large catalogs)**
- `make context` profiles every table into `context/tables/<table>/` (`profile.md`/`profile.json`: types, meanings,
  nulls, ranges, top values, samples) and creates a `notes.md` for the team's own notes; rerunning keeps the notes.
- `search_catalog` finds tables and columns by meaning across names, descriptions, hints, notes and common values
  ("Starbucks" finds `businesses.brand`). `describe_table` now includes the notes.
- Past `[data] full_schema_up_to` tables (default 50) the prompt lists only table names and descriptions; the agent
  searches for the rest. `include`/`exclude` in the semantic file take patterns (`scratch_*`).

**Method files: the customer's own metrics and formulas**
- One markdown file per method in `context/methods/` (format in its README): a TOML header with when to use it,
  parameters (defaults, ranges, guidance), inputs, a check and how to show it, then the maths in plain words.
- The prompt lists only each method's name and one line, so a large library costs little; the agent calls
  `read_method` when a question matches, picks the parameters, and puts a "Method and assumptions" card on the dashboard.
- Three kinds: `description` (the agent writes the SQL), `sql` (functions created in DuckDB at start-up) and `python`
  (`run_method` runs `<name>.py` in a separate process with a time limit, no keys in its environment, and no network
  where the OS allows: sandbox-exec on macOS, a network namespace on Linux). The agent never supplies code.
- First library, from Atlas: `huff_market_share`, `brand_dna_fit`, `weight_robustness`, `gravity_weight` (SQL
  `huff_weight()`) and `catchment`. Each worked example is an eval, and Huff and catchment are checked against Atlas.

**Shared work and distance functions**
- A dashboard can declare `queries`: `{"id": "scored", "sql": "..."}` runs once, before the components, and each
  component reads it as a table (`select count(*) from scored where ...`). The Starbucks whitespace example went from
  ~15 s to ~4 s this way. `render_dashboard` reports `query_ms` per component so slow ones are easy to spot.
- Built-in SQL functions: `dist_m(lat1, lon1, lat2, lon2)` (great-circle metres) and `within_m(..., metres)`, a join
  condition whose bounding box keeps joins fast. They replace the hand-written degrees-to-metres formula.

**Interactive maps and travel-time questions**
- Every map (points, areas, hex, a chart's Map tab) is an interactive MapLibre map on real tiles: drag to pan, scroll to
  zoom, hover for popups. The basemap is `[maps] basemap` in `config.toml`: free Carto tiles by default, or any MapLibre
  style URL / XYZ tile URL with your key (`{key}` placeholder). Downloaded pages use the keyless basemap unless
  `key_in_shared_pages = true`, so a key never leaks through a shared file.
- The agent can call maps APIs as tools when a question needs them: `geocode`, `isochrone` (reachable area in N minutes
  or meters), `directions` (distance, time, route) and `travel_times` (an origin × destination drive-time matrix, stored
  as a SQL table `travel_<name>` for "nearest by drive time"), behind a `MapsProvider` interface with Google Maps Platform
  and NextBillion.ai providers. `radius_zone` (straight-line) works with no key.
- Zones become SQL: `select name from businesses where coffee and in_zone('antara_10min', lat, lon)`. Counts still come
  from queries; the zone and any route draw on maps through a map component's `layers`.
- Example: "Show me all coffee shops within a 10 min drive of Plaza Antara" → find the mall in `businesses.center_name`
  → `isochrone(minutes=10)` → SQL with `in_zone` → a points map with the zone as a layer.
  `python scripts/build_map_views.py` rebuilds `docs/demo/examples/datachat_map_views.html` with all map examples.
- Open saved pages over http, not by double-clicking: the map engine doesn't start on `file://` pages (charts do).
  `make demos` serves `docs/demo` at http://localhost:8000. Pages served by the app or a web host work as they are.

Demos: `docs/demo/story_commute_core.html` (a story authored like the LLM path) and
`docs/demo/story_businesses_offline.html` (the offline auto-story).

## Deploy a demo (Hugging Face Spaces, free)

The free CPU Space (16 GB RAM) runs the app as a Docker container from `deploy/Dockerfile`.

```bash
pip install -e ".[deploy]"
hf auth login                                   # once, with a *write* token from huggingface.co/settings/tokens
make deploy-hf SPACE=<your-username>/atlas-site-selection
```

The script creates the Space, stores your local `config.toml` as the private Space secret `CONFIG_TOML`
(written back to `config.toml` when the container starts; never uploaded as a file) and uploads code, data and
models. Set `[app] passcode` in `config.toml` first: the Space URL is public and the passcode protects your LLM key.
Rerun the same command to redeploy. Set the Space variable `APP=datachat_app.py` to serve the data chat instead. Free Spaces sleep after ~48 h without visitors and wake on the next visit.

## How it compares to the TomTom site-selection agent (our reference)

| | TomTom agent toolkit | Atlas |
|---|---|---|
| Factor weights | hand-set defaults (reach 30 / spend 30 / competition 25 / access 15) | hand-set **plus a learned Brand DNA** from every store the brand already runs in CDMX |
| Is the model any good? | not measured | leave-one-alcaldía-out spatial CV per brand (Starbucks AUC 0.91, Cielito Querido 0.93) |
| Competition | count of rivals | **Huff gravity model** over every rival → demand captured, demand **cannibalised** from own stores, net |
| Uncertain weights | single ranking | **Monte-Carlo robustness**: P(site stays in top-k) over 400 weight draws; fragile picks flagged |
| What-if | – | simulate a competitor (or yourself) opening anywhere → % demand change per affected store |
| Population / income / footfall | listed as "not measured" | Censo 2020 by block (9.14M residents), DENUE employee bands (daytime workers), schooling/cars/internet as affluence proxy |
| Explanations | factor scores | points per factor + local model drivers + evidence + A/B/C data-confidence grade |
| Evals | – | golden questions with independent ground truth, Huff invariants, SQL-safety test |

## Architecture
```
data/raw (INEGI DENUE, Censo 2020, OSM) ──build.py──▶ data/store (parquet, H3 res-10 micro-cells, brand models)

siteagent/
  store.py       load the store            geo.py         distances, text helpers
  areas.py       resolve any area          features.py    400 m catchments → model features
  brand_dna.py   learned brand model       huff.py        market share, cannibalisation, what-if
  profiles.py    site / area profiles      ranking.py     scoring, gates, robustness, white space, lookalikes
  engine.py      facade over the above
  tool_specs.py  JSON schemas              tools.py       11 tools (never raise)
  agent.py       Anthropic / OpenAI loop   planner.py + answers.py   offline planner
  map_layers.py, charts.py, deck.py, report.py   presentation
app.py           Streamlit UI (map left, chat right, weight sliders, gate, HTML site report)
RULES.md         agent rules + metric definitions        evals/   golden questions
legacy/          the original 06000 prototype (reference only)
```

### Tools
`area_profile` · `rank_sites` · `find_whitespace` · `brand_dna` · `profile_site` · `compare_sites` ·
`simulate_opening` · `lookalikes` · `run_sql` (read-only DuckDB) · `make_chart` · `list_brands`

### Brand DNA – spatial cross-validation (leave one alcaldía out)
| Brand | Stores | Spatial-CV AUC | Stores in top-10% cells |
|---|---|---|---|
| Oxxo | 1495 | 0.780 | 27% |
| Farmacias Similares | 398 | 0.715 | 24% |
| 7-Eleven | 347 | 0.893 | 60% |
| Starbucks | 258 | 0.911 | 66% |
| Circle K | 201 | 0.885 | 56% |
| Farmacias del Ahorro | 133 | 0.779 | 39% |
| Domino's | 129 | 0.793 | 34% |
| Chedraui | 116 | 0.689 | 26% |
| Sanborns | 101 | 0.897 | 67% |
| Farmacia Guadalajara | 97 | 0.651 | 26% |
| Krispy Kreme | 87 | 0.931 | 80% |
| KFC | 86 | 0.818 | 50% |
| Smart Fit | 84 | 0.848 | 47% |
| Vips | 74 | 0.863 | 61% |
| Little Caesars | 72 | 0.768 | 35% |
| Burger King | 66 | 0.856 | 52% |
| Cielito Querido | 63 | 0.934 | 90% |
| Subway | 50 | 0.881 | 51% |
| Bodega Aurrera | 36 | 0.675 | 22% |
| Walmart | 24 | 0.833 | 55% |

AUC of 0.85 or higher means the brand's footprint follows a clear pattern, so the DNA fit is a strong signal.
Ubiquitous formats (Oxxo, Similares, Chedraui) score lower: they are everywhere, and that is itself a finding.
For those brands, put more weight on Huff net capture and less on DNA fit.

## Honest limits
- No rent, measured footfall, card spend or sales. Schooling, car and internet are proxies for income;
  employee bands are a proxy for daytime population.
- Census blocks with no businesses are placed at their AGEB centroid (graded in the data-confidence score).
- Transit is taken from DENUE metro / light-rail / BRT records (operator sites), so it is approximate.
- OSM points of interest and streets exist only for 06000 today. The rest of the city runs on DENUE + Censo.

## Next steps
1. Add a walking-isochrone catchment (TomTom / NextBillion) to replace the 400 m circle.
2. Bring in Mapillary storefront checks (`inspect_outlet`) and the satellite `scan_zone` for informal retail.
3. Calibrate Huff λ and attractiveness with any client sales data, and add rent from listings.
4. Move to a React + MapLibre UI (v2).
