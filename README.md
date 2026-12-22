# Food_deliveryDataset — CSC4600 Mini Project

Predictive Modelling, Projection & Interactive Dashboard for **CSC4600 Data Mining** (Universiti Putra Malaysia, FSKTM).

- **Dataset:** Kaggle Food Delivery Dataset (`https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset`, `train.csv`, public and de-identified)
- **Audit Snapshot:** 45,593 raw rows × 20 columns → 41,953 rows × 21 columns after GPS outlier filtering (3,640 rows dropped), including engineered `distance_km`
- **Time Dimension:** `Order_Date` from `2022-02-11` to `2022-04-06` (44 unique daily dates — flagged for lecturer approval at the Week 6 proposal update against the 24-point projection requirement)
- **Target Variable:** `Time_taken(min)` (mean 26.31, SD 9.38, median 26.0, min 10.0, max 54.0)
- **Privacy & Compliance:** De-identified public data only; no passwords, API keys, or personal identifiers (PDPA 2010, amended 2024)

## Repository Layout

```text
.
├── README.md
├── docs/
│   ├── data_card.md
│   └── meeting_notes.md
├── src/
│   └── data_pipeline.py
└── notebooks/
    └── 01_data_audit_and_pipeline.ipynb
