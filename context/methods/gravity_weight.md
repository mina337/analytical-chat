+++
name = "gravity_weight"
title = "Gravity (Huff) weight in SQL"
kind = "sql"
when_to_use = "weight anything by distance decay in plain SQL: a store's pull on a cell, distance-weighted demand, accessibility scores"
needs = "an attraction and a distance in metres (use dist_m)"
produces = "the SQL function huff_weight(attraction, distance_m, decay)"
check = "a store 1 km away with attraction 1 and decay 2 weighs exactly 1; halving the distance quadruples it"
show_as = "whatever the question needs; name the decay in the dashboard's assumptions"

[functions.huff_weight]
args = ["attraction", "distance_m", "decay"]
sql = "attraction * power(greatest(distance_m, 50) / 1000.0, -decay)"

[example]
check_sql = "select abs(huff_weight(1, 1000, 2) - 1) < 1e-9 and abs(huff_weight(3, 500, 2) - 12) < 1e-9 and huff_weight(1, 10, 2) = huff_weight(1, 50, 2)"
+++

## Maths
weight = attraction × (distance in km)^−decay, with distances under 50 m counted as 50 m so a cell on top of a
store doesn't get infinite pull. It is the same weight the huff_market_share method uses.

## Use
Share of a cell's pull that goes to one store, in SQL:

```sql
with pull as (
  select c.h10, s.id, huff_weight(case when s.brand is null then 1 else 2 end, dist_m(c.lat, c.lon, s.lat, s.lon), 2) as w
  from micro c join businesses s on within_m(c.lat, c.lon, s.lat, s.lon, 1200) and s.coffee
)
select h10, id, w / sum(w) over (partition by h10) as share from pull
```

Use decay 1–1.5 for destinations people travel to, 2–3 for convenience trips.
