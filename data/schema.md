# Dataset Schema

The pipeline expects a CSV with one row per apartment listing and the columns below.

## Required columns

| Column | Type | Description |
| --- | --- | --- |
| `id` | int / str | Unique listing identifier. Dropped before training (leakage). |
| `price` | float | Target variable. Listing price in the local currency. |
| `city` | str | City or settlement name. Categorical. |
| `rooms` | int | Number of rooms. `0` is treated as a studio, not missing. |
| `area_total` | float | Total area in square meters. |
| `area_living` | float | Living area in square meters. |
| `area_kitchen` | float | Kitchen area in square meters. |
| `floor` | int | Floor on which the apartment is located. |
| `floors_total` | int | Total floors in the building. |
| `house_type` | str | Building construction type (e.g. brick, panel, monolith). Categorical. |
| `build_year` | int | Year the building was constructed. |
| `balcony` | int / float | Number of balconies / loggias. `NaN` allowed. |
| `is_new_building` | int (0/1) | Whether listing is in a new-build. |
| `is_delivered` | int (0/1) | Whether the new-build has been delivered. `NaN` allowed. |
| `seller_type` | str | Seller category (e.g. owner, agency). Categorical. |
| `distance_to_center_km` | float | Distance from city center in km. |
| `has_metro` | int (0/1) | Whether the city has a metro system. |
| `nearest_metro_distance_km` | float | Distance to nearest metro station in km. `NaN` allowed when `has_metro = 0`. |

## Optional columns

| Column | Type | Description |
| --- | --- | --- |
| `price_per_m2` | float | Derived from `price / area_total`. Dropped automatically as leakage by `train_catboost.py`. |

## Notes

- Numeric columns may contain `NaN`; the ensemble pipeline imputes group-wise medians and adds `*_missing` indicator features.
- Categorical columns are filled with the literal string `"missing"` and passed to CatBoost as `cat_features`.
- The pipeline engineers additional features at training time (floor ratios, area shares, log-transforms, city-level interactions). Source columns above are sufficient input.
