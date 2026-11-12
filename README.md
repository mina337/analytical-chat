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
Rerun the same command to redeploy. Free Spaces sleep after ~48 h without visitors and wake on the next visit.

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
