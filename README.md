# Telecom customer churn prediction with PySpark

**Mohini Patil** · PySpark RDDs · Spark SQL · MLlib · Decision trees

Which customers should a retention team prioritize for outreach? This project compares churn across contract types and evaluates a decision tree on customer records it did not see during training or model selection.

[Notebook](churn.ipynb) · [Training script](train.py) · [Metrics](results/metrics.json) · [Data](data/churn.csv)

## Where churn concentrates

Of 7,043 customers, **1,869 (26.5%)** churned. Month-to-month customers accounted for **1,655 of those departures (88.6%)**.

![Churn rates for three contract types](charts/contracts.png)

| Contract | Customers | Churned | Rate |
| --- | ---: | ---: | ---: |
| Month-to-month | 3,875 | 1,655 | 42.7% |
| One year | 1,473 | 166 | 11.3% |
| Two year | 1,695 | 48 | 2.8% |

Month-to-month customers are a reasonable starting point for a retention experiment. Contract choice may also reflect tenure or customer preferences. A controlled test would help determine whether outreach changes outcomes.

## Model evaluation

Depth **6** achieved the highest validation ROC AUC (0.826). The split included 4,264 training, 1,373 validation and 1,406 test records.

| Test metric | Result |
| --- | ---: |
| ROC AUC | 0.833 |
| Precision | 60.5% |
| Recall | 50.6% |

The model flagged 291 customers. Of those, 176 churned and 115 stayed. It missed 172 of the 348 churners. A team aiming to reach more at-risk customers could compare lower thresholds on validation data against outreach costs.

Contract, tenure and internet service contributed the most to the tree's split importance. These rankings describe this model and do not establish causation.

## How the analysis works

1. Remove the unique customer ID from the supplied telecom CSV. The included dataset has 19 predictors and the Churn outcome. Yes is the positive class.
2. Count outcomes with RDD map and reduceByKey. Compute contract rates with Spark SQL DataFrames.
3. Split before preprocessing using seed 100 and approximate 60/20/20 proportions. Fit mean imputation for TotalCharges (11 missing values) and categorical indexing on training records only.
4. Assemble the features and compare depths 2, 4, 6, 8 and 10 by validation ROC AUC. Evaluate the selected model on held-out records with probability scores.

## Why separate validation matters

The [original experiment](results/original_depths.csv) compared 19 depths on the same 30% split and fitted preprocessing before splitting. Its depth-6 ROC AUC was 0.797. At depth 20, training AUC reached 0.988 while comparison AUC fell to 0.690. This motivated a separate validation split for the revised pipeline.

![Historical training and comparison ROC AUC by tree depth](charts/depth.png)

## Run locally

Use Python 3.12 with Java 17 or 21 available on PATH. From the repository root run

```bash
python -m pip install -r requirements.txt
python train.py
```

Alternatively, run `python -m jupyter lab churn.ipynb` and execute the cells in order. Both paths run Spark locally with two threads and write results/metrics.json. The historical chart and contract breakdown are static snapshots. Split membership can vary with Spark partitioning.

This is a classification exercise on a single snapshot. No observation dates or future prediction window were provided, so the test measures performance on held-out customers from the same dataset.
