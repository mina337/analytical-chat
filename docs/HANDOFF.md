# Area agent – handoff (as of 7 Nov 2026)

## What exists
- Report (published): https://claude.ai/artifact/BboEvtB68BCB2AkybDoHoe
  "Centro Histórico 06000 outlet intelligence": PepsiCo distribution lens + café site-selection lens,
  non-technical explorer (7 question tabs, story panel, evidence checklist cards).
- Folder: nao/area-agent/
  - data/raw/: denue_09_csv.zip (INEGI DENUE May 2026, all CDMX), denue_06000_bbox.csv (bbox extract),
    osm_06000.json (OSM POIs), osm_streets_06000.json (streets), ageb_mza_urbana_09_cpv2020_csv.zip +
    censo2020_cuauhtemoc_mza.csv (Censo 2020 by block, Cuauhtémoc)
  - data/imagery/: Mapillary photos (CC BY-SA) + Esri satellite demo mosaic
  - scripts/: analyze.py (area, channels, OSM match), build_data.py (page data, confidence, chains,
    plazas, streets), site_lens.py (café scoring), template.html (page template)

## Key decisions
- Build our OWN thin agent (not nao as-is); borrow nao ideas: rules file, metric definitions,
  golden-question evals. One engine, two lenses (distribution for PepsiCo, site selection for retailers).
- Agent tools: run_sql (DuckDB spatial), run_python (sandboxed geopandas/h3/plotly), show_map,
  show_chart, inspect_outlet (Mapillary + vision), scan_zone (satellite, behind go/no-go test),
  walk_catchment (TomTom/NextBillion isochrones), match_customers (geocoding agent).
- UI v1: Streamlit + pydeck (map left, chat right); v2: React + MapLibre/deck.gl.
- Street imagery: Mapillary (needs a developer token). Satellite: licensed provider for production.

## Data access gotcha
- Cloud workspace and Mac shell are blocked from INEGI/OSM/Mapillary/Esri. Data was fetched through
  the Claude app's built-in browser (JS fetch + download into ~/Downloads), then copied here.

## Area definition
- 10 H3 res-9 cells where 06000 is the majority DENUE postal code (~1 km²). Note DENUE stores
  postal codes without the leading zero ("6000") – zero-pad before filtering.

## Site-selection lens (current, illustrative)
- Candidates: H3 res-10 cells with >=5 DENUE businesses within 60 m (63 cells).
- Within 300 m: all businesses (30), metro distance (20), OSM tourism anchors (15), pop-weighted
  schooling (10), census residents (10), few cafés (15). Gate: no candidate within 300 m of a Starbucks
  (removes 39/63). Min-max scaled, glass-box points per factor.
- Not measured: rent, measured footfall, income (schooling is proxy), client sales.

## TomTom reference (to model the site-selection agent on)
- Demo: https://docs.tomtom.com/demos/map-site-selection-agent-react
- Code: github.com/tomtom-international/maps-sdk-js/tree/main/examples/map-site-selection-agent-react
- Agent Toolkit plugin (@tomtom-org/maps-sdk-plugin-agent-toolkit) on Vercel AI SDK; any compatible LLM.
- Tools: profileSite, rankSites (gates, then min-max factors; default weights reach 30 / spend 30 /
  competition 25 / access 15), findWhitespace (0.6 demand + 0.4 distance from rivals),
  compareCatchments (cannibalisation), generateSiteReport, updatePreferences, clarifyIntent.
- Its own "not measured": footfall, population, income/spend, revenue -> our open-data layers fill this.

## Next step
- Build the site-selection agent: data-layer builder (any area), scoring tools as agent tools,
  map + chat UI, golden-question evals. Start from 06000 data already here.
