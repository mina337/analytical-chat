+++
name = "weight_robustness"
title = "Weight robustness (Monte-Carlo)"
kind = "python"
when_to_use = "test whether a weighted ranking's top picks survive when the weights are uncertain; use after any weighted score"
needs = "a table of candidates with one numeric column per factor (and lat, lon to enforce spacing)"
produces = "each candidate with its score (0–100), rank, stay_in_top (share of weight draws in which it stays in the top k) and a robust / borderline / fragile label"
check = "with no spacing, the stay_in_top shares add up to exactly top_k"
show_as = "the top candidates as a table or bar chart of stay_in_top, with the label; state weights, draws and top_k"

[parameters.weights]
type = "object"
guidance = "factor column → weight, e.g. {workers = 30, office_workers = 20, residents = 10}; higher is better for every factor"

[parameters.top_k]
type = "integer"
default = 10
range = [1, 50]

[parameters.draws]
type = "integer"
default = 400
range = [50, 2000]

[parameters.concentration]
default = 30.0
range = [5.0, 200.0]
guidance = "how close the drawn weights stay to the given ones: 30 lets each weight move by about a third"

[parameters.min_spacing_m]
default = 0.0
range = [0.0, 5000.0]
guidance = "picks closer than this to a better pick are skipped (needs lat and lon); 0 to rank freely"

[inputs.candidates]
columns = []
description = "one row per candidate with the factor columns named in weights"

[example]
parameters = { weights = { workers = 30, office_workers = 20, pobtot = 10 }, top_k = 10 }
check_sql = "select abs(sum(stay_in_top) - 10) < 1e-6 and min(stay_in_top) >= 0 and max(stay_in_top) <= 1 and count(*) filter (where rank <= 10) = 10 from {result}"

[example.inputs]
candidates = "select h10, lat, lon, colonia, workers, office_workers, pobtot from micro where alcaldia = 'Cuauhtémoc' and units >= 40"
+++

## Maths
1. Each factor is scaled to 0–1 by its percentile rank among the candidates.
2. **score** = 100 × Σ weight × factor ÷ Σ weights; **rank** orders by score (ties by row order).
3. Weights are drawn `draws` times from a Dirichlet distribution centred on the given weights (concentration
   controls the spread). For each draw the top `top_k` (respecting `min_spacing_m`) are picked.
4. **stay_in_top** = the share of draws in which a candidate is picked.

## Reading the result
Above 0.6 the pick is **robust**: it survives most reasonable weightings. 0.3–0.6 is **borderline**. Below 0.3 it is
**fragile**: it is in the top only because of the exact weights chosen. Report how many of the base top k are robust.
