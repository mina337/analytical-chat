+++
name = "huff_market_share"
title = "Huff market share"
kind = "python"
when_to_use = "estimate the demand a new site would capture, and how much it takes from the brand's own stores (cannibalisation)"
needs = "candidate points (lat, lon, optional label) and a brand; demand and competitors come from the data store"
produces = "one row per candidate: captured, cannibalised and net demand (person-equivalents per day) and the cannibalisation ratio"
check = "a site next to an existing store must cannibalise more than one far from any store"
show_as = "a ranking of net demand with a map tab or points map; state the parameters in a Method and assumptions card"

[parameters.brand]
type = "string"
guidance = "the brand opening the site, spelled as in businesses.brand, e.g. Starbucks"

[parameters.distance_decay]
default = 2.0
range = [1.0, 3.0]
guidance = "how fast a store's pull fades with distance; higher for convenience formats, lower for destinations"

[parameters.max_trip_m]
default = 1200
range = [300, 1300]
guidance = "the longest trip a shopper makes to this format; 1,200 m is a walking catchment for urban retail"

[parameters.own_brand_attraction]
default = 3.0
range = [1.0, 6.0]
guidance = "how strongly the new store pulls compared with an independent (1) or another chain (2)"

[inputs.candidates]
columns = ["lat", "lon"]
description = "the sites to evaluate; add a label column to name them"

[example]
parameters = { brand = "Starbucks" }
check_sql = "select (select cannibalised from {result} where label = 'next to a store') > 10 * (select cannibalised from {result} where label = 'far from stores')"

[example.inputs]
candidates = "select 'next to a store' as label, lat + 0.0003 as lat, lon from (select lat, lon from businesses where brand = 'Starbucks' order by id limit 1) union all select 'far from stores', 19.2869, -99.0046"
+++

## Maths
Each ~100 m demand cell spends in proportion to person-equivalents: residents + 0.7 × workers + visitors (hotels,
culture, universities, malls), scaled by a schooling-based spend index. It splits that spend across every store
within `max_trip_m` in proportion to attraction ÷ (distance in km)^`distance_decay` (distances under 50 m count as
50 m). Stores of the brand and other chains attract 2, independents 1; the new site attracts `own_brand_attraction`.

- **captured**: the spend the new site wins.
- **cannibalised**: the part of it that the brand's own stores lose.
- **net** = captured − cannibalised; **cannib_ratio** = cannibalised ÷ captured.

## Reading the result
Rank candidates by **net**. A cannibalisation ratio above about 0.4 means much of the site's trade comes from the
brand's own stores. Values are relative person-equivalents, not sales: compare sites with each other, never quote them
as revenue.

## Pitfalls
Competitors are the businesses of the brand's own activity codes, so a brand with mixed formats is approximate.
The model sees no rent, visibility or opening hours.
