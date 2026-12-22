# Data Card: Food Delivery Dataset (CSC4600 Mini Project)

- **Source:** Kaggle — `gauravmalik26/food-delivery-dataset` (`train.csv`, public, de-identified)
- **Raw Size:** 45,593 records, 20 attributes
- **Post-Filter Size:** 41,953 records, 21 attributes (after GPS outlier removal and `distance_km` engineering)
- **Target Variable:** `Time_taken(min)` (numeric regression; mean = 26.31, SD = 9.38, median = 26.0, min = 10.0, max = 54.0)
- **Time Dimension:** `Order_Date` from `2022-02-11` to `2022-04-06` (44 unique daily points; flag for lecturer approval against the 24-point projection guideline)
- **Privacy & Compliance:** No personal identifiers retained in modelling features; raw `ID`, `Delivery_person_ID`, `Order_Date`, `Time_Orderd`, and `Time_Order_picked` excluded from feature matrices. Handled in line with PDPA 2010 (amended 2024) rules.
- **Data Quality & Cleaning Decisions:**
  - Normalized string-encoded `"NaN"` and `"conditions NaN"` tokens to `np.nan`.
  - Parsed `Time_taken(min)` from `"(min) <val>"` strings to `float`.
  - Dropped 3,640 records with invalid near-zero/zero GPS coordinates prior to Haversine distance calculation.
  - Remaining missingness (e.g., `Delivery_person_Ratings`: 1,763; `Delivery_person_Age`: 1,719; `City`: 1,114) is imputed strictly inside CV training folds (`SimpleImputer` + `OneHotEncoder` + `StandardScaler`) to prevent leakage.
- **Known Limitations:** GPS filtering removes ~8% of records (potential selection bias for urban/edge cases); short 44-day window constrains multi-month seasonality modeling.
