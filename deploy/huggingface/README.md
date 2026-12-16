---
title: Atlas Site Selection
emoji: 📍
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Site selection for retail, warehouses and data centers
---

# Atlas – site-selection agent

One agent, two regions, four site-selection use cases, all on open data. Pick the region and the use case in the
sidebar, or open a region directly with `?region=cdmx` or `?region=dfw` at the end of the link.

| Use case | Mexico City | Dallas–Fort Worth, Texas |
|---|---|---|
| Retail store (where should a brand open, white space, what-if a competitor opens) | ✓ | ✓ |
| Last-mile delivery station | ✓ | ✓ |
| Regional distribution center | ✓ | ✓ |
| Data center | ✓ | ✓ |

Every number comes from a tool: learned location patterns validated by leaving one district out, Huff market share
with cannibalisation, hard gates (flood zones, distance to power or freeways) and robustness checks on the weights.

Data: INEGI DENUE, Censo 2020 and CDMX risk atlas (Mexico City); Overture Maps, Census 2020, ACS 5-year, LEHD LODES,
FEMA flood zones and National Risk Index, PeeringDB (Dallas–Fort Worth). Proof of concept; access is by passcode.
