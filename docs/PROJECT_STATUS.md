# AssetIQ Project Status

## Current Status


- Last updated: December 14, 2026
- Latest completed milestone: Traditional ML Baselines
- Current phase: Phase 6 - Deep Learning
- Development branch: feature/deep-learning
- Next milestone: DL01 PyTorch Dense Autoencoder
- Completed baseline models: B01, B02, B03, B04
- Spark version: 4.2.0
- Scikit-learn version: 1.7.2
- MLflow version (latest run): 3.12.0
- Test partition evaluated: No

## Completed Deliverables

- MetroPT-3 dataset ingestion
- Schema and sensor validation
- Source record validation
- Timestamp validation
- Exploratory data analysis
- Compressor operating state analysis
- Documented failure-event analysis
- Temporal segmentation
- Rolling-window eligibility analysis
- Data dictionary
- Reproducible data quality reports


## Dataset Statistics

| Metric | Value |
|---|---:|
| Observations | 1,516,948 |
| Sensor features | 15 |
| Analog sensors | 7 |
| Digital sensors | 8 |
| Missing values | 0 |
| Duplicate timestamps | 0 |
| Nominal sampling interval | 10 seconds |
| Sampling tolerance | 8-15 seconds |
| Continuous segments | 364 |
| Documented failure events | 4 |

## Dataset Partitions

| Partition | Observations | Failure events |
|---|---:|---:|
| Training | 214,850 | 0 |
| Validation | 429,182 | 1 |
| Testing | 872,916 | 3 |

## Engineering Decisions

- Preserve original timestamps.
- Preserve source record identifiers.
- Prevent windows from crossing temporal segments.
- Prevent windows from crossing dataset partitions.
- Use elapsed-time rolling windows.
- Do not interpolate across data interruptions.
- Compare global and operating-state-aware models.
- Evaluate documented failure events individually.

## Known Limitations

- Dataset is not fully labeled.
- Unreported observations are not necessarily healthy.
- Only four documented failure events are available.
- Sampling intervals contain timestamp jitter.
- Failure event F003 has incomplete telemetry coverage.
- Early warning capability has not yet been demonstrated.
- Full-dataset descriptive exploration was performed.


Phase 2 - Databricks and Unity Catalog Setup

- Configure Databricks workspace.
- Create Unity Catalog storage.
- Upload MetroPT-3 into a managed volume.
- Validate PySpark connectivity.
- Prepare Bronze Delta Lake ingestion.

Phase 3.1 - Bronze Delta Lake Ingestion

- Validated source CSV schema
- Standardized all source column names
- Preserved all original sensor observations
- Implemented source-file lineage metadata
- Implemented ingestion timestamp tracking
- Created managed Delta Lake table
- Implemented non-destructive, repeatable CTAS ingestion
- Validated source and destrination record equality
- Inspected Delta Lake transaction history
- Implemented Spark SQL aggregation queries
- Generated Bronze ingestion validation report

Phase 3.2 - Silver Delta Lake Transformation

- Versioned Bronze Delta Lake ingestion
- Explicit sensor data type enforcement
- Null and non-finite value validation
- Binary sensor validation
- Chronological dataset parititioning
- PySpark window functions
- Temporal discontinuity detection
- Continuous segment generation
- Persistent Silver Delta Lake table
- Source-to-destination integrity validation
- Advanced Spark SQL validation queries

Phase 4 - Gold Feature Engineering

- Versioned Silver Delta Lake ingestion
- Elapsed-time rolling window calculations
- Rolling means and standard deviations
- Compressor operating-state duration
- Compressor state transition frequency
- Compressor duty-cycle approximation
- Low-pressure activation rules
- Pressure different features
- Oil temperature change features
- Model-readiness validation
- Independent rolling calculation verification
- Machine Learning feature manifest
- Persistent Gold Delta Lake Table

Phase 5.1 - Global Statistical Anomaly Detection

- Versioned Gold Delta Lake Ingestion
- Training only statistical parameter estimation
- Maximum absolute Z-scoer anomaly scoring
- Empirical anomaly threshold calculation
- Consecutive-reading alert confirmation
- Documented failure-event evaluation
- Candidate early-warning lead-time calculation
- Unreported alert bruden measurement
- MLflow experiment tracking
- Model parameter and evaluation report generation

Phase 5.2 - Operating State Aware Statistical Baseline

- Operating-state-specific statistical parameter estimation
- State-conditioned anomaly scoring
- Empirical training threshold calculation
- Persistent anoamly alert generation
- Failure detection and candidate warning evaluation
- Detection availabiltiy metrics
- Alert occupancy measurement
- B01 versus B02 performance comparison


Phase 5.3 - Raw Sensor Isolation Forest

- Unsupervised Isolation Forest model training
- Multivariate anomaly scoring using 15 sensors
- Batched model inference
- Source record score alignment validation
- Empirical training threshold calibration
- Failure-event detection and warning evaluation
- Alert burden and occupancy analysis
- Computational performance benchmarking
- B01, B02, amd B03 comparison

Phase 5.4 - Engineered Feature Isolation Forest

- Isolation Forest training using 69 Gold Features
- Controlled comparison against raw sensor Isolation Forest
- Training-only anomaly threshold calibration
- Batched Anomaly scoring
- Source record score alignment validation
- Failure detection and candidate warning evaluation
- Alert burden and occupancy analysis
- Model serialization validation
- MLflow model artifact tracking
- Four-model baseline performance comparison

Phase 6.1 - PyTorch Dense Autoencoder

- PyTorch dense autoencoder implementation
- Training only feature standardization
- Four-dimensional latent representation
- Unsupervised Reconstruction Learning
- Reconstruction error anomaly scoring
- Empirical training threshold calibration
- Event-level failure detection
- Alert burden and occupancy analysis
- Model serialization validation
- MLflow neural network artifact tracking
- Five-model performance comparison

Phase 6.2 - PyTorch LSTM Autoencoder

- Versioned Databricks Parquet data export
- Local CUDA-based PyTorch training
- Causal time-series sequence construction
- Temporal segment boundary validation
- Chronological dataset partition preservation
- Lazy sequence generation
- LSTM encoder-decoder implementation
- Training-only feature standardization
- Temporal reconstruction anomaly scoring
- Empirical anomaly threshold calibration
- Failure-event evaluation
- Alert burden and occupancy analysis
- Six-model performance comparison

Phase 6.3 GRU Autoencoder

- Reuse of versioned Databricks Parquet data export
- Local CUDA-based PyTorch training
- Causal time-series sequence construction
- Temporal segment boundary validation
- Chronological dataset partition preservation
- Lazy sequence generation
- GRU encoder-decoder implementation
- GRU and LSTM comparison
- Seven-model performance comparison
- Held-out test partition preservation

Phase 7.1 - Model Error Analysis

- Seven-model performance comparison
- Saved LSTM and GRU checkpoint restoration
- Original model score and threshold reproduction
- Sensor-level reconstruction error decomposition
- Constant and near-constant feature analysis
- Training and validation distribution drift analysis
- Operating-state-specific performance diagnostics
- Anomaly score distribution analysis
- Alert episode duration and fragmentation analysis
- Recurrent model agreement and disagreement analysis
- Inference readiness and coverage diagnostics
- Versioned development score cache generation
- MLflow diagnostic experiment tracking
- Held-out test partition preservation

Phase 7.2 - Feature Ablation Experiments

- Controlled siz-configuration GRU ablation study
- Original GRU checkpoint reproduction
- Constant and near-constant sensor removal experiments
- Analog-only sensor configuration
- Bounded digital sensor preprocessing
- Training-only preprocessing and threshold calibration
- Consistent temporal sequence construction and model hyperparameters
- Sensor-level reconstruction error attribution
- Operating-state-specific alert analysis
- Alert burden and occupancy comparison
- Exploratory Pareto performance analysis
- Failure detection preservation across all configurations
- Model checkpoint serialization and validation
- Six-configuration developement score cache generation
- MLflow experiment tracking
- Held-out test partition preservation


Phase 7.3 - Alert Policy Optimization

- Development anomaly score cache reuse
- Original alert policy reproduction across six GRU configurations
- Causal alert state-machine implementation
- Temporal segment and missing-observation boundary handling
- Training-derived anomaly threshold sensitivity analysis
- Consecutive-reading confirmation optimization
- Alert hysteresis implementation
- Recovery persistence optimization
- Notification cooldown implementation
- Alert episode and notification burden separation
- 84 model-policy configuration evaluations
- Failure detection and candidate warning evaluation
- Operational alert burden and occupancy analysis
- Exploratory Pareto frontier analysis
- Two Pareto-optimal model-policy candidates identified
- MLflow policy optimization tracking
- Held-out test partition preservation

Phase 7.4 - Inference Readiness Optimization

- Versioned model checkpoint and preprocessing restoration
- Original anomaly score reproduction
- Shortlisted alert policy reproduction
- Sequence-only inference eligibility implementation
- Removal of unnecessary rolling-feature readiness restrictions
- Causal temporal sequence boundary validation
- Additional inference scoring for 24,261 observations per model
- Fixed-threshold and training-recalibrated threshold comparison
- 24 matched model-policy-readiness evaluations
- Inference readiness delay reduced from 54.05 minutes to one second
- Operational alert burden and detection latency comparison
- Expanded development score cache generation
- MLflow inference readiness tracking
- Held-out test partition preservation

Phase 7.5 - Final Held-Out Model Evaluation

- Frozen model candidate selection
- Versioned Databricks test partition export
- Git-based evaluation protocol verification
- Frozen checkpoint and preprocessing restoration
- Held-out temporal sequence inference
- Four-candidate performance comparison
- Three-event documented failure evaluation
- Detection latency and early-warning analysis
- Alert burden and occupancy evaluation
- Generalization and deployment readiness assessment
- MLflow held-out experiment tracking
- Experimental deployment limitations documented

Phase 8.1 - Model Packaging and MLflow Model Registry

- Frozen model checkpoint integrity validation
- Portable PyTorch inference bundle
- Model input and output contract definition
- CPU and CUDA numerical parity analysis
- CUDA-based inference qualification
- Single-window and batch inference validation
- CPU inference rejection and fallback prevention
- Inference latency and throughput benchmarking
- Reusable inference module implementation
- MLflow model serialization and reload validation
- Versioned MLflow Model Registry registration
- Experimental deployment limitations documented

Phase 8.2 - FastAPI Streaming Service

- REST API development using FastAPI and Uvicorn
- Versioned MLflow model registry integration
- CUDA-only inference with CPU fallback prevention
- Sensor input schema and numerical validation
- Stateful streaming inference with rolling sequence buffers
- Temporal continuity and segment boundary validation
- Frozen P03 alert policy implementation
- Stream lifecycle management and state isolation
- Request validation and transactional error handling
- Fixed-size CUDA execution batching and window padding
- Batch-shape numerical discrepancy identification'
- Synthetic API and streaming validation
- Zero threshold decision and alert-state discrepancies
- Single-request and batch-request inference validation

Phase 8.3 - Docker CUDA Containerization

- Linux-based Docker image development
- Docker desktop and WSL 2 GPU integration
- NVIDIA CUDA 12.8 container runtime qualification
- Pinned Python and PyTorch dependency configuration
- Portable MLflow model registry replication
- Cross-platform model artifact path normalization
- Frozen model checkpoitn and source integrity verification
- Non-root container execution
- Containerized FastAPI and Uvicorn Service
- CUDA-only inference and CPU fallback rejection validation
- Zero threshold, alert-state, and scoring discrepancies
- Single-request and fixed-branch inference parity validation
- HTTP latency benchmarking across 129 batch requests

Phase 8.4 - CI/CD Pipeline and Automated Testing

- Github actions CI/CD workflow implementation
- Automated pull request and branch-based validation
- GitHub-hosted Linux runner integration
- Pinned Python and CPU test dependency configuration
- Automated Python source syntax validation
- FastAPI and fixed-batch inference regression testing
- Automated JUnit test reporting and aritfact generation
- CT01 qualification evidence and provenance verification
- Cross-platform LF/CRLF source integrity validation
- Automated rejection of modified or unqualified serving code
- Git commit ancestry and model registry provenance verification
- Branch-restricted experimental continuous delivery
- Successful GitHub-hosted continuous integration validation
- Successful continuous delivery validation on the main branch

Phase 8.5 - Azure Hybrid Cloud-Edge Deployment

- Deployment cost estimation and resource lifecycle management
- Azure Container Registry publication of the qualified CUDA image
- Immutable container digest and filesystem integrity verification
- Azure Linux VM provisioning and configuration
- Registry-scoped, pull-only managed identity authentication
- Encrypted SSH-based cloud-to-edge communication
- Loopback-only FastAPI inference endpoint
- Hybrid cloud-edge CUDA inference architecture
- Zero anomaly score, threshold decision, and alert-state discrepancies
- Automated Azure VM deallocation and local container cleanup
- Azure Monitor platform metrics collection implemened; samples unavailable during qualification

Phase 8.6 - Monitoring Dashboard

- Implemented interactive monitoring dashboard for CUDA-based anomaly detection
- Integrated verified FastAPI inference responses, anomaly scores, sensor measurements, stream readiness, and simulated alerts
- Integrated historical Docker and Azure deployment performance
- Verified container cleanup and loopback-only API access
- Preserved frozen model, threshold, and held-out test isolation

## Next Milestone - Dashboard Operational Observability