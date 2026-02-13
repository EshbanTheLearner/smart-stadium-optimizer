# Smart Stadium Operations Optimizer

An ML-powered platform for optimizing stadium operations during large-scale sporting events. It combines historical FIFA World Cup data with synthetic operational metrics to deliver attendance forecasting, incident risk prediction, and resource allocation — all accessible through an interactive dashboard and a REST API.

## Features

- **Attendance Forecasting** — Predicts expected attendance using venue, match stage, team strength, and weather factors (Random Forest, XGBoost, Gradient Boosting with automatic model selection)
- **Incident Risk Prediction** — Classifies matches as high or low risk for security, medical, and technical incidents (Random Forest Classifier with balanced class weights)
- **Resource Optimization** — Recommends optimal staffing levels (security, medical, operations) based on attendance, match importance, and historical incident trends
- **Interactive Dashboard** — Streamlit-based multi-venue command center with KPI cards, trend charts, correlation heatmaps, and a live prediction interface
- **REST API** — FastAPI endpoints for real-time predictions, batch processing, and health monitoring
- **Docker Support** — Containerized deployment with health checks

## Project Structure

```
smart-stadium-optimizer/
├── run.py                  # Main entry point — orchestrates the full pipeline
├── api.py                  # FastAPI REST API for model predictions
├── dashboard.py            # Streamlit interactive dashboard
├── Dockerfile              # Container configuration
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # Loads FIFA World Cup CSVs and generates synthetic data
│   ├── feature_engineering.py  # Temporal, match, operational, and incident features
│   └── models.py           # ML model training, evaluation, and persistence
├── notebooks/
│   └── exploratory_analysis.ipynb  # EDA notebook
├── data/                   # CSV datasets (not tracked in git)
│   ├── WorldCupMatches.csv
│   ├── WorldCups.csv
│   ├── stadium_operations.csv
│   └── stadium_operations_features.csv
└── models/                 # Trained model artifacts (not tracked in git)
    ├── attendance_model.joblib
    ├── incident_model.joblib
    └── resource_model.joblib
```

## Getting Started

### Prerequisites

- Python 3.10+

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd smart-stadium-optimizer

# Create a virtual environment
python -m venv dev
dev\Scripts\activate        # Windows
# source dev/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Data Setup

Download the FIFA World Cup dataset from [Kaggle](https://www.kaggle.com/datasets/abecklas/fifa-world-cup) and place the CSV files in the `data/` directory:

- `WorldCupMatches.csv`
- `WorldCups.csv`

### Running the Full Pipeline

```bash
python run.py --mode both
```

This runs the complete pipeline in order:

1. **Data Loading** — Reads World Cup CSVs and generates synthetic operational data
2. **Feature Engineering** — Creates temporal, match, operational, incident, and rolling features
3. **Model Training** — Trains and evaluates all three models, saves the best to `models/`
4. **Dashboard Launch** — Optionally opens the Streamlit dashboard

You can also run individual stages:

```bash
python run.py --mode pipeline    # Train models only
python run.py --mode dashboard   # Launch dashboard only
```

### Launching the Dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501` with views for:

- Overview with KPI cards
- Attendance forecasting charts
- Incident analysis and correlation heatmaps
- Resource optimization scatter plots
- Multi-venue command center (8 simulated stadiums)
- AI prediction interface

### Starting the API Server

```bash
python api.py
```

API available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

#### API Endpoints

| Method | Endpoint              | Description                        |
|--------|-----------------------|------------------------------------|
| GET    | `/`                   | Root — lists available endpoints   |
| GET    | `/health`             | Health check and loaded models     |
| POST   | `/predict/attendance` | Predict match attendance           |
| POST   | `/predict/incidents`  | Predict incident risk level        |
| POST   | `/predict/resources`  | Optimize resource allocation       |
| POST   | `/predict/batch`      | Batch predictions                  |

### Docker

```bash
docker build -t smart-stadium .
docker run -p 8501:8501 -p 8000:8000 smart-stadium
```

## ML Models

| Model                  | Algorithm                | Target                | Key Metrics          |
|------------------------|--------------------------|-----------------------|----------------------|
| Attendance Forecasting | XGBoost / Random Forest  | Expected attendance   | MAE, RMSE, R², MAPE |
| Incident Prediction    | Random Forest Classifier | High-incident flag    | Accuracy, F1, AUC    |
| Resource Optimization  | XGBoost Regressor        | Total staff needed    | MAE, RMSE, R²       |

## Tech Stack

- **ML**: scikit-learn, XGBoost, LightGBM
- **Data**: pandas, NumPy, SciPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Dashboard**: Streamlit
- **API**: FastAPI, Uvicorn, Pydantic
- **Deployment**: Docker, Azure ML (optional)
