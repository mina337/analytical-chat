# businesses

462,729 rows. One row per registered establishment in CDMX (INEGI DENUE, May 2026).

- hint: cp is a 5-digit zero-padded postal code string, e.g. '06000'.
- hint: Names and activities are in Spanish and upper case; match with ILIKE '%...%'.
- hint: workers is the midpoint of DENUE's employee band (3 = 0–5 people … 300 = 251+); sum it for 'daytime workers'.
- hint: brand is NULL for independents; only 24 national chains are tagged.
- hint: alcaldia values carry accents: 'Coyoacán', 'Benito Juárez', 'Álvaro Obregón'.

| column | type | meaning | nulls | distinct | range or top values |
|---|---|---|---|---|---|
| id | VARCHAR | DENUE establishment id | 0.0% | 453,993 | 12299604, 11845788, 11845785, 11845786, 11845789 |
| name | VARCHAR | establishment name (Spanish, upper case) | 0.0% | 322,904 | CONSULTORIO DENTAL, CONSULTORIO DENTAL SIN NOMBRE, CONSULTORIO MEDICO, PAPELERIA SIN NOMBRE, POLLERIA SIN NOMBRE |
| code | VARCHAR | SCIAN 6-digit activity code | 0.0% | 1,001 | 461110, 812110, 461130, 465311, 463211 |
| activity | VARCHAR | activity description (Spanish), e.g. 'Comercio al por menor en tiendas de abarrotes' | 0.0% | 927 | Comercio al por menor en tiendas de abarrotes, ultramarinos , Salones y clínicas de belleza y peluquerías, Comercio al por menor de frutas y verduras frescas, Comercio al por menor de artículos de papelería, Comercio al por menor de ropa, excepto de bebé y lencería |
| street | VARCHAR | street name | 0.0% | 18,782 | NINGUNO, GENERAL ANAYA, INSURGENTES SUR, CENTRAL LAZARO CARDENAS, MANZANA O EDIFICACION CONTIGUA |
| colonia | VARCHAR | neighbourhood (colonia) | 0.0% | 3,251 | CENTRO, CENTRAL DE ABASTO, ZONA CENTRO, MORELOS, AGRÍCOLA ORIENTAL |
| center_type | VARCHAR | type of shopping centre or market the business sits in; NULL when on the street | 77.9% | 19 | MERCADO PUBLICO, CENTRO Y PLAZA COMERCIAL, EDIFICIO COMERCIAL Y DE SERVICIOS, CENTRAL DE ABASTO, PASAJE Y ANDADOR COMERCIAL |
| center_name | VARCHAR | name of that shopping centre or market | 77.8% | 3,804 | CENTRAL DE ABASTOS CDMX, SIN NOMBRE, MERCADO MERCED NAVE MAYOR, MERCADO JAMAICA VIVE, HORTALIZAS Y SUBASTA |
| alcaldia | VARCHAR | borough (one of 16 alcaldías) | 0.0% | 15 | Iztapalapa, Cuauhtémoc, Gustavo A. Madero, Venustiano Carranza, Tlalpan |
| unit_type | VARCHAR | premises type: Fijo = fixed premises, Semifijo = semi-fixed stall | 0.0% | 2 | Fijo, Semifijo |
| lat | DOUBLE | latitude | 0.0% | 324,547 | 19.11483732, 19.5798737 |
| lon | DOUBLE | longitude | 0.0% | 329,809 | -99.35439456, -98.94522793 |
| cp | VARCHAR | postal code | 0.0% | 1,749 | 06000, 09040, 09700, 06010, 15810 |
| workers | SMALLINT | employees (band midpoint) | 0.0% | 7 | 3, 300 |
| year | SMALLINT | year the establishment was registered in DENUE (2010–2026) | 0.0% | 16 | 2010, 2026 |
| category | VARCHAR | broad category: retail, food_retail, food, office, health, cafe, school, grocery_big, fitness_leisure, culture, bar, hotel, higher_ed, other | 0.0% | 14 | other, retail, food_retail, food, office |
| brand | VARCHAR | national chain brand (Starbucks, Oxxo, 7-Eleven, …) or NULL | 99.2% | 21 | Oxxo, Farmacias Similares, 7-Eleven, Starbucks, Circle K |
| coffee | BOOLEAN | true for coffee shops | 0.0% | 2 | False, True |
| transit | VARCHAR | brt / metro / trolley_lightrail for transit operator sites, empty otherwise | 99.9% | 3 | metro, trolley_lightrail, brt |
