# micro

33,959 rows. Pre-aggregated grid of ~100 m hexagons (H3 res 10) combining businesses and census per cell; good for density and mix questions.

- hint: Average schooling for an area = sum(school_x) / sum(p_15ymas).
- hint: Counts are per hexagon; sum them by alcaldia, colonia or cp.

| column | type | meaning | nulls | distinct | range or top values |
|---|---|---|---|---|---|
| units | FLOAT | businesses in the cell | 0.0% | 294 | -0.0, 2320.0 |
| workers | FLOAT | daytime workers in the cell | 0.0% | 1,219 | -0.0, 12013.0 |
| office_workers | FLOAT | workers in office-type businesses | 0.0% | 613 | -0.0, 5025.0 |
| coffee | FLOAT | coffee shops | 0.0% | 10 | -0.0, 14.0 |
| chain_coffee | FLOAT | chain coffee shops | 0.0% | 8 | -0.0, 10.0 |
| mall_units | FLOAT | businesses inside shopping centres | 0.0% | 140 | -0.0, 972.0 |
| market_units | FLOAT | businesses inside public markets | 0.0% | 203 | -0.0, 2282.0 |
| street_vendors | FLOAT | semi-fixed stalls | 0.0% | 75 | -0.0, 337.0 |
| new_units | FLOAT | businesses registered 2024 or later | 0.0% | 145 | -0.0, 1611.0 |
| transit | FLOAT | transit stations | 0.0% | 6 | -0.0, 6.0 |
| n_cafe | FLOAT |  | 0.0% | 25 | -0.0, 59.0 |
| n_food | FLOAT |  | 0.0% | 66 | -0.0, 232.0 |
| n_bar | FLOAT |  | 0.0% | 9 | -0.0, 13.0 |
| n_grocery_big | FLOAT |  | 0.0% | 11 | -0.0, 15.0 |
| n_food_retail | FLOAT |  | 0.0% | 120 | -0.0, 1590.0 |
| n_retail | FLOAT |  | 0.0% | 192 | -0.0, 802.0 |
| n_hotel | FLOAT |  | 0.0% | 6 | -0.0, 6.0 |
| n_culture | FLOAT |  | 0.0% | 10 | -0.0, 16.0 |
| n_higher_ed | FLOAT |  | 0.0% | 13 | -0.0, 42.0 |
| n_school | FLOAT |  | 0.0% | 13 | -0.0, 15.0 |
| n_health | FLOAT |  | 0.0% | 62 | -0.0, 319.0 |
| n_fitness_leisure | FLOAT |  | 0.0% | 9 | -0.0, 13.0 |
| n_office | FLOAT |  | 0.0% | 52 | -0.0, 181.0 |
| n_other | FLOAT |  | 0.0% | 93 | -0.0, 377.0 |
| pobtot | FLOAT | residents | 0.0% | 1,887 | -0.0, 11127.0 |
| p_15ymas | FLOAT | residents aged 15+ | 0.0% | 1,650 | -0.0, 9686.0 |
| school_x | DOUBLE | sum of years of schooling over residents 15+ | 0.0% | 22,076 | -0.0, 135918.24 |
| vivpar_hab | FLOAT | households | 0.0% | 771 | -0.0, 3658.0 |
| vph_autom | FLOAT | households with a car | 0.0% | 561 | -0.0, 3313.0 |
| vph_inter | FLOAT | households with internet | 0.0% | 709 | -0.0, 4227.0 |
| pocupada | FLOAT | employed residents | 0.0% | 1,248 | -0.0, 7046.0 |
| p_18a24 | FLOAT | residents aged 18–24 | 0.0% | 362 | -0.0, 1043.0 |
| lat | DOUBLE |  | 0.0% | 33,803 | 19.114459858419178, 19.579562185518398 |
| lon | DOUBLE |  | 0.0% | 34,861 | -99.35446763131021, -98.94471552150245 |
| alcaldia | VARCHAR | borough | 0.0% | 16 | Iztapalapa, Gustavo A. Madero, Tlalpan, Álvaro Obregón, Xochimilco |
| colonia | VARCHAR | most common colonia in the cell | 0.0% | 1,935 | , CENTRO, SAN MIGUEL TOPILEJO, AGRÍCOLA ORIENTAL, AGRÍCOLA PANTITLAN |
| cp | VARCHAR | most common postal code in the cell | 0.0% | 1,239 | , 09700, 14500, 08500, 12100 |
