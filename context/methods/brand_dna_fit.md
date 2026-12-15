+++
name = "brand_dna_fit"
title = "Brand DNA fit"
kind = "python"
when_to_use = "score how much each location looks like the places a brand already chose (learned from all its stores); lookalike search"
needs = "points (lat, lon, optional label) and a brand with at least 15 stores"
produces = "one row per point: fit_probability (0–1), fit_percentile against the whole city (0–1), and the model's spatial cross-validated AUC"
check = "the brand's own store locations must score higher on average than ordinary busy cells"
show_as = "fit percentile as a hex or points map, or a ranking; say the AUC in the Method and assumptions card"

[parameters.brand]
type = "string"
guidance = "spelled as in businesses.brand; needs at least 15 stores"

[inputs.points]
columns = ["lat", "lon"]
description = "the locations to score"

[example]
parameters = { brand = "Starbucks" }
check_sql = "select avg(fit_percentile) filter (where label = 'store') > avg(fit_percentile) filter (where label = 'other') + 0.2 from {result}"

[example.inputs]
points = "select * from ((select 'store' as label, lat, lon from businesses where brand = 'Starbucks' order by id limit 30) union all (select 'other', lat, lon from micro where units >= 10 order by h10 limit 30))"
+++

## How the model works
For each brand, a classifier learns what lies within 400 m of its stores (workers, residents, offices, schooling,
transit, hotels, competitors and more) compared with other urban cells. It is validated by leaving one alcaldía out
at a time, so the AUC says how well it predicts stores in a borough it never saw. Atlas keeps the better of
gradient boosting and logistic regression.

- **fit_probability**: the model's probability that a store of this brand would sit here.
- **fit_percentile**: where that probability falls among all of the city's cells (0.9 = top 10%).
- **auc_spatial_cv**: 0.5 is chance, above 0.8 is strong.

## Pitfalls
It learns where the brand already is, not where it would succeed: a fit percentile is a lookalike score, not a sales
forecast. Brands with fewer than 15 stores are refused.
