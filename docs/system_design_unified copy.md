# Unified AI Commerce Intelligence Platform

## Multimodal Deep Learning Recommendations + Classical ML Demand Forecasting, in One Production System

---

# 1. Problem Definition and Business Analysis

## Problem Statement

Modern commerce and content platforms face two problems that are usually solved by two separate teams with two separate stacks:

1. **Discovery** — users are overwhelmed by volume and need personalized, content-aware recommendations (text, images, video, engagement behavior).
2. **Supply** — the items being recommended (products, sponsored posts, inventory-backed content) have finite stock, and poor demand forecasting causes shortages, overstock, and lost revenue.

Today these are typically built as two disconnected systems: a deep-learning recommendation engine that has no idea an item is about to go out of stock, and a classical-ML forecasting engine that has no idea which items are being pushed hardest to users. Each optimizes its own metric in isolation, and the business loses value at the seam between them.

This platform merges both into **one production system with a shared data/serving/MLOps backbone**, where the two model families exchange signals instead of operating blind to each other:

- The **recommendation engine** (deep learning: multimodal embeddings, two-tower retrieval, ranking) decides *what to show and to whom*.
- The **forecasting engine** (classical ML: gradient-boosted trees on tabular data) decides *what is safe to promote and what needs to sell down*, and consumes recommendation-driven exposure as a demand signal.

## Use Case

When a user opens the application:

1. The system retrieves the user profile and historical interactions.
2. The system generates/loads a user embedding and retrieves candidate items via vector search (DL retrieval).
3. The system fetches current inventory status and demand forecasts for those candidates (classical ML forecasting).
4. The ranking model scores candidates using **both** personalization signals (embedding similarity, engagement propensity) **and** business/inventory signals (stockout risk, overstock flag, forecasted demand).
5. Personalized, inventory-aware recommendations are displayed.
6. Resulting interactions (views, likes, purchases) flow back as training data for the recommenders **and** as an added demand-signal feature for the forecasting model.

Examples this design generalizes to:

* Social-commerce feeds that recommend sponsored/product posts (Instagram/TikTok/Pinterest-style) without recommending items about to go out of stock.
* Marketplace or retail apps that personalize the home feed while steering traffic toward overstocked SKUs.
* News/media feeds where "supply" is replaced by editorial capacity or ad inventory, and the same architecture still applies.

---

## Business Questions and Answers

### How can the platform increase engagement while protecting margin and inventory health?

Relevant content increases clicks, likes, shares, and watch time — but relevance alone can over-recommend items that are about to sell out or under-recommend high-margin overstocked items. The ranking model is trained on a composite objective: predicted engagement **and** a business-value term derived from the forecasting engine (stockout penalty, overstock bonus). This is the core reason the two systems are unified rather than kept separate.

### How can new content/products be recommended before receiving interactions or sales history?

Multimodal embeddings (text, image, video) let brand-new items be recommended by content similarity alone (cold-start via DL). Symmetrically, brand-new SKUs with no sales history get an initial demand estimate from the classical ML model using product/category priors (cold-start via ML), until enough transactional history accumulates.

### How can recommendation quality and forecast accuracy both improve over time?

Both model families retrain on a schedule from the same growing interaction/transaction log, evaluated independently and compared against their own baselines before promotion (see §7).

### How can the platform support millions of users and SKUs?

Vector databases and precomputed embeddings give sub-linear retrieval for personalization; the forecasting side batches predictions per SKU/store nightly and caches them for the ranking step to read at low latency. Both share the same containerized, autoscaling serving layer.

### How do recommendations and inventory decisions inform each other operationally?

* **Recommendation → Forecasting:** impression/exposure counts per item become a feature ("recommended_impressions_7d") in the demand model, since being recommended causally lifts demand.
* **Forecasting → Recommendation:** stockout risk and overstock flags become re-ranking features/filters, and a hard business rule can exclude items below a safety-stock threshold outright.

---

## Data Questions

### What data does each side need?

**Deep learning / recommendation side:**
User profiles, posts/products (caption, hashtags, category, image, video), interactions (viewed, liked, commented, shared, watch_time), comments.

**Classical ML / forecasting side:**
Sales transactions, inventory levels/safety stock/reorder points, promotions, holidays, and (new, from the merge) recommendation exposure counts per item.

Both sides share the **product/post identifier** as the join key — this is the single most important shared-schema decision that makes the merge work (see §2, `item_id`).

### How should positive/negative examples and forecast targets be generated?

* Recommendation labels: likes/comments/shares/long watch = positive; skipped/very short watch/ignored = negative.
* Forecasting targets: `sales_next_7_days`, `sales_next_30_days`, `sales_next_90_days`, plus a derived `stockout_risk` classification (forecasted demand vs. current inventory + safety stock).

### How should missing values be handled?

Missing captions → empty text; missing media → excluded or default embedding. Missing numerical/tabular features (sales, inventory) → statistical imputation plus validation rules (schema, negative-value, duplicate checks) before either model touches the data.

---

## Security Questions

* User and transaction data encrypted at rest and in transit; access control via IAM roles restricting who can read raw PII vs. aggregated features.
* API endpoints (both recommendation and forecast/inventory endpoints) require authentication tokens, authorization rules, input validation, HTTPS, and rate limiting.
* Only authenticated inventory managers/ML operators can trigger uploads or retraining for the forecasting side; the recommendation side's retraining is fully automated but gated by the same model-registry approval step.
* AWS resource controls: IAM roles, VPC networking, security groups, S3 bucket policies, encryption at rest/in transit — applied uniformly to both model families since they share infrastructure.

---

## Model Design Questions

### Why keep deep learning *and* classical ML instead of picking one?

Because the two problems have different data shapes and different cost/benefit tradeoffs:

* Recommendation relevance depends on **unstructured, semantic content** (images, video, free text) — this is exactly what deep multimodal encoders are for. A GBDT model cannot consume raw pixels or video usefully.
* Demand forecasting depends on **structured tabular time series** (sales, inventory, promotions, seasonality) — XGBoost/Random Forest are simpler, cheaper, more interpretable, and generally match or beat deep learning on this kind of tabular data, with far lower operational cost.

Using deep learning for both would mean paying DL infrastructure/latency cost for a tabular problem where it buys no accuracy. Using classical ML for both would mean giving up entirely on content understanding and cold-start. The merged design uses each technique where it has genuine leverage, and lets them exchange features at the ranking boundary.

### Why a Two-Tower retrieval architecture for recommendations?

Enables offline embedding generation, fast ANN retrieval, and scalability independent of the forecasting pipeline's batch cadence.

### Why a ranking model as the fusion point?

The ranking model is where the two systems actually meet: candidate posts/products arrive from DL retrieval; the ranker consumes DL similarity scores *and* classical-ML-derived business features (stockout risk, overstock flag, forecasted demand, promotion status) side by side. This is a standard learning-to-rank feature-fusion pattern — it does not require the two upstream models to share an architecture, only a schema.

### Why gradient-boosted trees (XGBoost) as the production forecasting model?

Excellent performance on tabular data, fast batch/online prediction, industry-standard, easy to interpret for business stakeholders who need to trust an inventory decision.

---

## Evaluation Questions

**Recommendation quality:** Precision@K, Recall@K, NDCG@K, MAP, CTR, Watch Time.
**Forecast quality:** MAE, RMSE, MAPE, R².
**Fused business metric (new, from the merge):** sell-through rate of recommended-and-in-stock items, revenue-per-session adjusted for stockouts avoided, and overstock reduction rate attributable to recommendation-driven promotion. This is the metric that only exists because the two systems are unified — neither model family can be evaluated on it alone.

**Production monitoring (both sides):** latency, error rate, resource utilization, data/embedding drift, forecast drift, recommendation-quality trend, inventory-alert volume.

---

## Production Questions

### How should the two services be deployed relative to each other?

As one platform, two serving paths, one gateway:

* DL encoders + two-tower + ranker → SageMaker endpoints (or ECS/Kubernetes) — latency-sensitive, GPU-capable.
* XGBoost/Random Forest forecasting → lighter-weight batch job (Step Functions/Lambda or a small SageMaker endpoint) producing a nightly forecast/risk table that the ranker reads at request time from a fast cache — no need for the forecast itself to be computed synchronously per-request.
* A single FastAPI gateway fronts both, exposing `/recommendations` (fused output) alongside `/forecast` and `/inventory-risk` (direct access for the dashboard/business users).

### How can recommendations stay fast at scale?

Embedding indexes, vector databases, precomputed embeddings, caching — plus precomputed (not on-the-fly) forecast/risk lookups, so the latency-sensitive path never waits on a GBDT batch job.

---

## Maintenance Questions

### How often should each side retrain?

* DL recommendation models: daily/weekly, depending on interaction volume.
* Forecasting models: daily (short-horizon) to weekly (longer-horizon), aligned with sales data refresh.
* Both retraining pipelines are independent (different cadences, different triggers) but share the same validation → evaluation → model-registry → deploy-if-better pattern, and both write to the same MLflow registry so the ranking model always knows which forecast/embedding model versions produced its input features.

### How is drift detected across both sides?

Production distributions (interaction patterns, sales/inventory distributions) compared against training distributions; significant deviation triggers alerts and retraining workflows for the affected side independently — a forecast drift does not force a recommendation retrain and vice versa, since they're decoupled at the feature-schema boundary.

---

## Final Project Success Criteria

The project is successful if it can:

* Produce personalized, multimodal-content-aware recommendations
* Forecast demand and flag inventory risk from tabular data
* Fuse both into a single ranked, inventory-aware recommendation output
* Serve in real time at scale with independent retraining cadences per model family
* Detect drift and retrain each side without destabilizing the other
* Improve CTR/engagement *and* sell-through/inventory-health metrics simultaneously
* Deploy as one cloud-native system with shared monitoring and a single model registry

---

# 2. Data Sources and Data Design

## Shared Identifier

```text
item_id      # the single key joining "post" (DL side) and "product/SKU" (ML side)
```

Every other schema below is otherwise unchanged from each system's original design — the merge does not force the two data models into one shape, it only requires that both sides key on `item_id` so the ranking step can join a DL similarity score to an ML forecast/risk row for the same item.

## Data Sources

### User Data
```text
user_id
age_group
gender
country
interests
registration_date
```

### Item Data (post/product — unified)
```text
item_id
author_id / supplier
caption / product_name
hashtags / category
brand
price
image_path
video_path
creation_date
```

### Interaction Data (DL side)
```text
interaction_id
user_id
item_id
viewed
liked
commented
shared
watch_time
recommended_impressions_7d   # NEW: feeds the forecasting model
timestamp
```

### Comment Data
```text
comment_id
user_id
item_id
comment_text
timestamp
```

### Sales / Transaction Data (ML side)
```text
transaction_id
item_id
store_id
date
quantity_sold
sales_amount
```

### Inventory Data (ML side)
```text
item_id
store_id
inventory_level
safety_stock
reorder_point
```

### Promotions / Holidays (ML side)
```text
promotion_id, item_id, start_date, end_date, discount
date, holiday_name, region
```

---

## Data Loading

```text
CSV Files
SQL Databases
AWS S3
BigQuery (optional, for large-scale behavioral tables)
External APIs
```

Implemented in a single `data_sources/` layer shared by both pipelines — one loader per source type, not per model family.

## Data Preparation

Implemented in `data_pipeline/`, split by data shape but sharing the same validation/orchestration entry point:

```text
Structured:   validate_data.py, clean_data.py, transform_data.py,
              feature_engineering.py (tabular: sales/inventory/promo features)
Unstructured: text_preprocessing.py, image_preprocessing.py,
              video_preprocessing.py, interaction_labeling.py
Shared:       recommendation_exposure_features.py  # NEW — computes
              recommended_impressions_7d for the forecasting feature set
```

## Data Storage

### S3
Raw data, processed data, media (images/videos), trained models (both DL checkpoints and ML pickles), reports.

### PostgreSQL / BigQuery
Users, items, interactions, comments, sales, inventory — relational/transactional store, shared schema keyed on `item_id`.

### Vector Database
User embeddings, item embeddings (FAISS / OpenSearch / pgvector) — DL side only.

### Feature Store
The join point: tabular forecast/risk features (ML side) and embedding-derived similarity features (DL side) are both written here per `item_id`, and the ranking model reads from a single feature-store lookup rather than querying two systems at request time.

---

# 3. Folder Structure

```text
unified-ai-commerce-platform/
│
├── app/                                   # FastAPI backend — single gateway
│   ├── main.py
│   ├── routes.py                          # /recommendations, /forecast, /inventory-risk
│   ├── schemas.py
│   ├── config.py
│   └── dependencies.py
│
├── frontend/
│   └── streamlit_app.py                   # recommendation demo + forecasting/inventory dashboard
│
├── data_sources/                          # shared ingestion layer
│   ├── csv_loader.py
│   ├── sql_loader.py
│   ├── s3_loader.py
│   ├── bigquery_loader.py
│   ├── image_loader.py
│   ├── video_loader.py
│   └── api_loader.py
│
├── data_pipeline/
│   ├── validate_data.py
│   ├── clean_data.py
│   ├── transform_data.py
│   ├── feature_engineering.py              # tabular features (ML side)
│   ├── text_preprocessing.py                # DL side
│   ├── image_preprocessing.py               # DL side
│   ├── video_preprocessing.py               # DL side
│   ├── interaction_labeling.py              # DL side
│   └── recommendation_exposure_features.py  # NEW: bridges DL exposure -> ML feature
│
├── storage/
│   ├── raw_store.py
│   ├── processed_store.py
│   ├── relational_store.py
│   ├── bigquery_store.py
│   ├── vector_store.py                      # DL side
│   ├── embedding_store.py                    # DL side
│   ├── feature_store.py                      # shared join point
│   ├── model_store.py
│   ├── recommendation_store.py
│   └── prediction_store.py                   # ML side
│
├── dl_models/                              # deep learning: content understanding + retrieval
│   ├── text_encoder.py                      # BERT / DistilBERT / SBERT
│   ├── image_encoder.py                     # ViT / ResNet / CLIP
│   ├── video_encoder.py                     # VideoMAE / TimeSformer
│   ├── train_two_tower.py                   # retrieval model training
│   ├── recommend.py
│   └── predict.py
│
├── classical_ml/                           # classical ML: tabular forecasting
│   ├── baseline_model.py                    # Linear Regression
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   ├── inventory_recommendation.py          # stockout/overstock logic
│   └── predict.py
│
├── ranking/                                 # fusion layer — the actual merge point
│   ├── train_ranker.py                      # learns on DL similarity + ML business features
│   ├── feature_fusion.py                    # joins DL + ML features on item_id
│   └── rank.py
│
├── services/                                # business logic layer
│   ├── recommendation_service.py            # orchestrates retrieval -> fusion -> ranking
│   ├── retrieval_service.py                 # DL
│   ├── forecasting_service.py               # ML
│   ├── inventory_service.py                 # ML
│   ├── ranking_service.py                   # shared
│   ├── embedding_service.py                 # DL
│   ├── model_registry.py                    # shared MLflow interface
│   └── alert_service.py                     # shared
│
├── evaluation/
│   ├── evaluate_recommendations.py          # Precision@K, Recall@K, NDCG@K, MAP, CTR
│   ├── evaluate_forecast.py                 # MAE, RMSE, MAPE, R²
│   ├── evaluate_fused_business_metrics.py   # NEW: sell-through, stockouts avoided
│   ├── compare_models.py
│   ├── ab_test_analysis.py
│   └── evaluation_report.md
│
├── observability/
│   ├── logging_config.py
│   ├── metrics.py
│   ├── data_drift.py
│   ├── embedding_drift.py                   # DL
│   ├── forecast_drift.py                    # ML
│   ├── model_monitoring.py
│   └── dashboard_notes.md
│
├── tests/
│   ├── test_api.py
│   ├── test_loaders.py
│   ├── test_preprocessing.py
│   ├── test_embeddings.py
│   ├── test_dl_models.py
│   ├── test_classical_ml_models.py
│   ├── test_ranking_fusion.py
│   └── test_recommendations.py
│
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── ecs_fargate.yaml                     # FastAPI gateway
│   ├── sagemaker_deployment.py              # DL endpoints
│   ├── step_functions_forecast.yaml         # ML batch retraining/scoring
│   └── github_actions.yml
│
├── docs/
│   ├── architecture.md
│   ├── data_sources.md
│   ├── model_design.md
│   ├── evaluation.md
│   ├── monitoring.md
│   └── deployment.md
│
├── sample_data/
│   ├── users.csv
│   ├── items.csv
│   ├── interactions.csv
│   ├── comments.csv
│   ├── sales.csv
│   ├── inventory.csv
│   ├── promotions.csv
│   └── holidays.csv
│
├── saved_models/
│   ├── text_encoder.pt
│   ├── image_encoder.pt
│   ├── video_encoder.pt
│   ├── two_tower_model.pt
│   ├── faiss_index.bin
│   ├── demand_model.pkl
│   ├── preprocessing_pipeline.pkl
│   └── ranking_model.pkl                    # fusion model
│
├── predictions/
│   ├── sample_recommendations.csv
│   └── sample_forecasts.csv
│
├── reports/
│   ├── recommendation_report.md
│   ├── forecast_report.md
│   ├── drift_report.md
│   └── monitoring_report.md
│
├── notebooks/
│   ├── exploration.ipynb
│   ├── embedding_generation.ipynb
│   └── model_experiments.ipynb
│
├── README.md
├── requirements.txt
├── .env.example
└── pyproject.toml
```

---

# 4. Models

## Deep Learning: Content Understanding & Retrieval

**Text Encoder** (BERT / DistilBERT / Sentence Transformers) — captions, hashtags, comments → embedding.
**Image Encoder** (ViT / ResNet / EfficientNet / CLIP) — images → embedding.
**Video Encoder** (VideoMAE / TimeSformer) — video → embedding.

**Two-Tower Retrieval Model**
```text
User Tower:  User Features → Neural Network → User Embedding
Item Tower:  Text + Image + Video Embeddings + Metadata → Neural Network → Item Embedding
Output:      Similarity Score (used for candidate generation via ANN search)
```

## Classical ML: Tabular Demand Forecasting

```text
Baseline:    Linear Regression
Candidate:   Random Forest Regressor
Production:  XGBoost Regressor
```

Targets: `sales_next_7_days`, `sales_next_30_days`, `sales_next_90_days`, plus a derived `stockout_risk` / `overstock_flag` classification comparing forecast to current inventory + safety stock.

## Fusion: The Ranking Model

This is the model that actually makes it "one project" rather than two projects sharing a folder.

```text
Input:
  - Two-Tower similarity score           (DL)
  - User/content embedding features      (DL)
  - Forecasted demand, stockout_risk,
    overstock_flag                       (ML)
  - Popularity, freshness, user history  (shared)

Output:
  Final ranking score = f(engagement_propensity, business_value)
```

Training data for the ranker combines DL retrieval logs with ML forecast/inventory snapshots as of the time each historical recommendation was served, so the model learns the real tradeoff between "most relevant" and "safe/valuable to promote."

---

# 5. Deployment Guide

## AWS Reference Architecture (Recommended)

### Core AWS Service Mapping

```text
Data Lake / Artifacts:
        - Amazon S3 (raw, processed, features, model artifacts, reports)

Transactional / Analytics Data:
        - Amazon RDS PostgreSQL (users/items/interactions/sales/inventory)
        - Amazon Redshift (optional for high-scale analytics)

Feature + Vector Layer:
        - SageMaker Feature Store (online/offline features keyed by item_id)
        - OpenSearch k-NN / pgvector / FAISS (ANN retrieval index)

Model Training / Registry:
        - SageMaker Training + Processing + Pipelines
        - SageMaker Model Registry (or MLflow if already standardized)

Online Inference:
        - SageMaker real-time endpoint: two-tower retrieval and ranker (latency-sensitive)
        - ECS Fargate FastAPI gateway: orchestration + business rules + API layer

Batch Forecasting:
        - EventBridge + Step Functions + Glue/Lambda + SageMaker XGBoost
        - Forecast/risk outputs written to Feature Store + DynamoDB/ElastiCache cache

API / Security / Networking:
        - API Gateway + WAF + Cognito/JWT auth
        - VPC private subnets, IAM least privilege, KMS encryption

Observability / Ops:
        - CloudWatch Logs/Metrics/Alarms, X-Ray tracing
        - SageMaker Model Monitor, Evidently reports, SNS alerts
```

### Real-Time Request Path on AWS

```text
Client
        -> API Gateway
        -> FastAPI on ECS Fargate
                        -> Retrieve candidates from vector index (OpenSearch/pgvector/FAISS service)
                        -> Fetch forecast_risk features from Feature Store cache (DynamoDB/ElastiCache)
                        -> Score with ranker endpoint (SageMaker)
        -> Return fused, inventory-aware recommendations
```

### Batch Forecast Path on AWS

```text
EventBridge schedule
        -> Step Functions workflow
                        -> Data validation + feature engineering (Glue/SageMaker Processing)
                        -> XGBoost retraining (SageMaker Training)
                        -> Batch forecast + stockout risk generation (Batch Transform/Processing)
                        -> Write forecast table to Feature Store + cache
                        -> Register model and emit monitoring metrics
```

## Deployment Steps (AWS)

1. Build the FastAPI gateway (`uvicorn app.main:app`) exposing fused `/recommendations` plus direct `/forecast` and `/inventory-risk` endpoints.
2. Build the Streamlit frontend combining the recommendation demo and the forecasting/inventory dashboard.
3. Containerize with Docker; run locally with `docker-compose up`.
4. Push images to AWS ECR.
5. Deploy the DL retrieval/ranking path to SageMaker endpoints (GPU for heavy encoders, CPU for lightweight rankers where possible).
6. Deploy the classical ML forecasting path as a scheduled batch workflow (EventBridge + Step Functions + SageMaker/Glue), writing forecast/risk outputs to Feature Store + cache. No synchronous per-request forecasting is required.
7. Front everything with API Gateway + WAF and run gateway services in private VPC-backed ECS services.
8. Configure CloudWatch dashboards/alarms and SageMaker Model Monitor for DL/ML quality, drift, and latency.
9. Schedule independent retraining workflows via EventBridge + Step Functions: one cadence for DL models, one for classical ML models, both landing in a shared model registry.

## Cost and Scaling Strategy (AWS)

1. Keep always-on endpoints only for latency-critical ranking/retrieval.
2. Use batch transform for nightly/periodic forecasts to avoid idle endpoint cost.
3. Enable endpoint auto-scaling on invocations-per-instance and p95 latency.
4. Prefer CPU/Graviton instances for tabular inference; reserve GPU for multimodal components.
5. Cache forecast-risk features near the serving path (DynamoDB or ElastiCache) to reduce join latency.
6. Start with one AWS region and expand to multi-region only when SLA requires it.

---

# 6. Evaluation and Monitoring

## Offline Evaluation
* Recommendation: Precision@K, Recall@K, NDCG@K, MAP, ROC-AUC.
* Forecasting: MAE, RMSE, MAPE, R² (70/15/15 train/val/test split, backtesting for time series).
* Fused: offline replay of historical fused-ranking decisions against actual sell-through outcomes.

## Online Evaluation
* Recommendation: CTR, like rate, comment rate, watch time, retention.
* Forecasting: realized vs. forecasted demand, stockout incidents avoided, overstock reduction.
* Fused business metric: revenue-per-session and sell-through rate for recommended-and-in-stock items — the number that did not exist before the merge.

## Monitoring Stack
* **CloudWatch:** latency, CPU, memory, request count, error rate — both serving paths.
* **Evidently:** data drift, embedding drift (DL), forecast/feature drift (ML), recommendation-quality and CTR trend.
* **SageMaker Model Monitor:** prediction drift, feature drift, data quality — DL endpoints.
* **MLflow:** experiment tracking and model registry shared by both model families, so the ranking model's training job can pin exact upstream model versions.

## Retraining Workflow (per side, independently triggered, shared pattern)

```text
New Interactions / New Sales Data
        ↓
Data Validation
        ↓
Feature Engineering (tabular and/or embedding, as applicable)
        ↓
Retraining (DL cadence: daily/weekly | ML cadence: daily/weekly)
        ↓
Evaluation against current production model
        ↓
Model Comparison
        ↓
Deploy If Better → MLflow Registry
        ↓
Ranking model periodically retrained on latest DL + ML feature snapshots
```

---

# Conclusion

This platform demonstrates that deep learning and classical machine learning are not competing choices but complementary tools that solve different halves of the same business problem: multimodal deep learning understands *what content/products are* well enough to recommend them from day one, while classical ML on tabular data understands *what the business can safely promote* well enough to protect margin and inventory health. Unifying them behind one data layer, one feature store, one ranking model, one model registry, and one deployment pipeline turns two single-purpose ML systems into a single production-grade decision engine — suitable for demonstrating end-to-end expertise across deep learning, classical ML, recommendation systems, MLOps, and cloud infrastructure in one coherent project.
