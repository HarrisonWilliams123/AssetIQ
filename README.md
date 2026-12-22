# AssetIQ

Industrial Predictive Maintenance Platform

AssetIQ is an end-to-end industrial machine learning
platform designed to detect abnormal equipment behavior
and investigate early warning opportunities using
multivariate industrial sensor data.

## Dataset

UCI MetroPT-3 Air Compressor Dataset

https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset

DOI: 10.24432/C5VW3R

License: CC BY 4.0

## Planned Technology Stack
- Python
- SQL
- Databricks
- PySpark
- Delta Lake
- Scikit-learn
- PyTorch
- MLflow
- FastAPI
- Docker
- Microsoft Azure

## Current Results

AssetIQ has completed initial data exploration and
validation of the MetroPT-3 industrial sensor dataset.

- 1,516,948 validated observations
- 15 industrial sensor features
- Zero missing or duplicate records
- 364 continuous temporal segments
- Four documented failure events
- Chronological training, validation, and test partitions
- Reproducible data quality and exploration reports

## Development Status

- [x] Data exploration and validation
- [x] Databricks and Unity Catalog
- [x] PySpark data pipelines
- [x] Bronze, Silver, and Gold Delta Tables
- [x] Time-series feature engineering
- [x] Statistical and machine learning baselines
- [x] PyTorch deep learning
- [x] MLflow experiment tracking
- [x] FastAPI inference service
- [x] Docker containerization
- [] Monitoring dashboard
- [] Azure deployment
