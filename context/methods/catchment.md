+++
name = "catchment"
title = "Catchment totals"
kind = "description"
when_to_use = "what lies within N metres of each point: workers, residents, businesses, transit, schooling around candidate sites or stores"
needs = "points with lat, lon; the micro grid (~100 m cells) supplies the totals"
produces = "one row per point with totals of the micro columns within the radius"
check = "totals must match Atlas's catchment index for the same points and radius"
show_as = "a table of the factors per site, or as inputs to a weighted score"

[example]
check_sql = "with p as (select 19.4326 as lat, -99.1332 as lon) select sum(m.workers) > 0 and count(*) > 20 from p join micro m on within_m(p.lat, p.lon, m.lat, m.lon, 500)"
+++

## SQL
Join the points to the micro grid with `within_m` and sum per point. Use the point's own key (an id, or lat and lon)
to group:

```sql
select p.id, p.lat, p.lon,
       sum(m.workers) as workers, sum(m.office_workers) as office_workers, sum(m.pobtot) as residents,
       sum(m.units) as businesses, sum(m.transit) as transit_stops,
       sum(m.school_x) / nullif(sum(m.p_15ymas), 0) as adult_schooling
from points p join micro m on within_m(p.lat, p.lon, m.lat, m.lon, 500)
group by p.id, p.lat, p.lon
```

## Rules
- Ratios over a catchment are ratios of sums (schooling = Σ school_x ÷ Σ p_15ymas), never averages of cell ratios.
- 400–500 m is a walking catchment; 1,000–1,500 m suits destinations. Say the radius on the dashboard.
- For many points, put this in a named query and read it from every component.
