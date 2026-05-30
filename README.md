# Flipkart Gridlock 2.0 — Traffic Demand Prediction

## Problem Statement

Predict **traffic demand** at road segments across Indian cities using tabular features.
This is a supervised regression problem evaluated on **R² Score** (higher is better, max 100).

## Dataset

| Split | Rows   |
|-------|--------|
| Train | 77,299 |
| Test  | 41,778 |

### Features

| Feature        | Type        | Description                              |
|----------------|-------------|------------------------------------------|
| geohash        | Categorical | Encoded location of road segment         |
| day            | Temporal    | Day of week / date                       |
| timestamp      | Temporal    | Time of day                              |
| RoadType       | Categorical | Type of road (highway, arterial, etc.)   |
| NumberofLanes  | Numerical   | Lane count on the segment                |
| LargeVehicles  | Numerical   | Count / proportion of large vehicles     |
| Landmarks      | Numerical   | Nearby landmark density                  |
| Temperature    | Numerical   | Ambient temperature (°C)                 |
| Weather        | Categorical | Weather condition                        |

### Target

| Column | Type       | Description                    |
|--------|------------|--------------------------------|
| demand | Continuous | Traffic demand (regression target) |

## Metric

**R² Score** — coefficient of determination. Leaderboard score = R² × 100.

## Project Structure

```
gridlock-2/
├── configs/
│   └── train_config.yaml   # All hyperparameters and settings
├── data/
│   ├── raw/                # Original data — READ ONLY, gitignored
│   └── processed/          # Transformed features, gitignored
├── notebooks/              # EDA and experimentation only
├── src/
│   ├── data/               # Data loading, preprocessing, feature engineering
│   ├── models/             # Model wrappers and ensemble logic
│   ├── features/           # Feature transformers and pipelines
│   ├── evaluation/         # Metrics, cross-validation, analysis
│   └── utils/              # Config loading, logging, helpers
├── submissions/            # Generated submission CSVs (gitignored except sample)
├── .env.example            # Env var template — copy to .env
├── requirements.txt        # Pinned dependencies
└── README.md
```

## Setup

```bash
# 1. Clone and enter the project
cd gridlock-2

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env        # Windows
# cp .env.example .env        # Linux/macOS
# Edit .env with your API keys

# 5. Place raw data
# Copy train.csv and test.csv into data/raw/
```

## Usage

```bash
# Run EDA notebook
jupyter notebook notebooks/

# Train a model (once src/ is populated)
python src/models/train.py --config configs/train_config.yaml

# Generate submission
python src/models/predict.py --config configs/train_config.yaml
```

## Contributing

Team contribution workflow, branch strategy, PR checklist, and quality rules are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

## Approach

1. **EDA** — distribution of demand, feature correlations, geohash clustering
2. **Feature Engineering** — temporal features from timestamp, geohash decoding, interaction terms
3. **Baseline** — XGBoost with default params + 5-fold CV
4. **Tuning** — Optuna hyperparameter search per model
5. **Ensemble** — Weighted blend of XGBoost + LightGBM + CatBoost
6. **Submission** — Best single model or ensemble based on CV score
