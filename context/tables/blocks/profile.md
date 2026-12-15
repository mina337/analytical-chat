# blocks

66,364 rows. 2020 census (INEGI Censo de Población y Vivienda) by city block (manzana): residents and household indicators.

- hint: Average schooling for an area = sum(graproes * p_15ymas) / sum(p_15ymas), never avg(graproes).
- hint: Shares of households = sum(vph_*) / sum(vivpar_hab) over blocks where both are NOT NULL (INEGI suppresses small blocks).
- hint: The census suppresses values for very small blocks (NULL); say so when a share depends on it.
- hint: vph_* counts use a slightly wider dwelling base than vivpar_hab, so a share near 100% can exceed it: cap at 100% and call it 'about all'.

| column | type | meaning | nulls | distinct | range or top values |
|---|---|---|---|---|---|
| nom_mun | VARCHAR | borough (alcaldía) name; same spelling as businesses.alcaldia | 0.0% | 15 | Iztapalapa, Gustavo A. Madero, Álvaro Obregón, Tlalpan, Coyoacán |
| ageb | VARCHAR | census tract code (AGEB) | 0.0% | 1,951 | 2051, 1699, 0128, 2441, 1164 |
| mza | VARCHAR | block number within the AGEB | 0.0% | 137 | 001, 002, 004, 003, 005 |
| lat | DOUBLE | block centroid latitude | 0.0% | 46,267 | 19.130458426666667, 19.57943441666667 |
| lon | DOUBLE | block centroid longitude | 0.0% | 46,370 | -99.34115327, -98.94784128 |
| pobtot | BIGINT | residents | 0.0% | 1,310 | 0, 10484 |
| p_15ymas | DOUBLE | residents aged 15+ | 2.5% | 1,122 | -0.0, 9686.0 |
| graproes | DOUBLE | average years of schooling of residents 15+ | 2.5% | 1,106 | -0.0, 18.79 |
| vivpar_hab | DOUBLE | occupied private dwellings (households) | 2.9% | 500 | -0.0, 1211.0 |
| vph_autom | DOUBLE | households with a car | 8.4% | 361 | -0.0, 2011.0 |
| vph_inter | DOUBLE | households with internet | 4.2% | 471 | -0.0, 2586.0 |
| pea | DOUBLE | economically active population | 2.6% | 856 | -0.0, 5870.0 |
| pocupada | DOUBLE | employed residents | 2.6% | 853 | -0.0, 5698.0 |
| p_18a24 | DOUBLE | residents aged 18–24 | 10.9% | 242 | -0.0, 1043.0 |
| pob65_mas | DOUBLE | residents aged 65+ | 11.1% | 224 | -0.0, 1156.0 |
