# Data

Dataset: **IBM Telco Customer Churn** (7,043 customers, 21 columns, ~26.5% churn).
Source: https://github.com/IBM/telco-customer-churn-on-icp4d (also on Kaggle as `blastchar/telco-customer-churn`).

```bash
python -m src.data_pipeline --download   # -> data/raw/Telco-Customer-Churn.csv
python -m src.data_pipeline              # -> data/processed/{train,val,test}.csv
```

The raw CSV is git-ignored; the download command above reproduces it.
