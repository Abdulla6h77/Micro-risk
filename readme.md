# MacroRisk

MacroRisk is a macroeconomic shock early warning system that scores which market sectors are drifting furthest from historical macro norms.

Instead of pretending short-horizon returns are cleanly predictable, the project focuses on **regime stress detection**: yield curve pressure, unemployment drift, inflation, policy rate changes, manufacturing weakness, retail softness, climate shocks, and tariff exposure are combined into a sector-level anomaly signal that powers an API and a Streamlit dashboard.

## What It Does

- Fetches macro, market, disaster, and filing-derived exposure signals
- Merges them into a unified sector-level modeling dataset
- Trains a production model and exports reusable artifacts
- Serves live sector risk scores through FastAPI
- Visualizes risk regimes, tariff exposure, historical stress, and scenario analysis in Streamlit
- Survives missing APIs or fresh environments by using realistic fallback data

## Core Idea

MacroRisk is built around a practical assumption:

**4-week market returns are noisy, but abnormal macro conditions are still measurable.**

So the model is used as a **stress-ranking engine**, not a directional price forecaster. The output is a normalized risk score from `0` to `100` for each sector, plus a simple risk label:

- `Normal`
- `Elevated`
- `High`
- `Critical`

## Project Structure

```text
Micro-risk/
|-- api/
|   |-- main.py
|-- dashboard/
|   |-- app.py
|-- data/
|   |-- fallback_data.py
|   |-- fetch_edgar.py
|   |-- fetch_fred.py
|   |-- fetch_noaa.py
|   |-- fetch_stocks.py
|   |-- merge_features.py
|   `-- *.csv
|-- model/
|   |-- train_model.py
|   `-- *.pkl / shap_summary.png
|-- run_pipeline.py
|-- readme.md
`-- requirement.txt
```

## Data Sources

- **FRED**: yield curve, unemployment, CPI, fed funds rate, manufacturing proxy, retail sales
- **Alpha Vantage**: sector ETF history and 4-week return targets
- **NOAA**: major U.S. climate disaster episodes
- **SEC EDGAR**: tariff-related filing mentions mapped to sectors

## Robust Judge-Friendly Pipeline

The repo now includes a single entrypoint:

```bash
python run_pipeline.py
```

When run, it:

1. Checks whether `data/master_dataset.csv` and model artifacts already exist
2. Skips expensive work if artifacts are already present
3. Rebuilds missing pieces if needed
4. Falls back gracefully if external APIs fail
5. Saves pipeline status to `data/pipeline_status.json`

### Fallback Behavior

If a live source is unavailable, the pipeline does **not** crash. It uses realistic fallback data so the API and dashboard still work on a clean machine.

Examples:

- FRED failure: synthetic macro indicators in realistic ranges
- Alpha Vantage failure: synthetic sector ETF history and sector returns
- NOAA failure: structured disaster fallback rows
- EDGAR failure: static sector tariff exposure variation

The API exposes this status at:

```text
GET /pipeline/status
```

## Setup

### 1. Create and activate your environment

```bash
python -m venv devpost
devpost\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirement.txt
```

### 3. Optional environment variables

You can add API keys in `.env`:

```env
FRED_API_KEY=your_key_here
ALPHA_VANTAGE_API_KEY=your_key_here
```

The project still runs without them because of the fallback pipeline.

## Running the Project

### Option A: Recommended first run

```bash
python run_pipeline.py
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run dashboard\app.py
```

### Option B: Let the API auto-bootstrap

The API will automatically call the pipeline on startup if model artifacts are missing:

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run dashboard\app.py
```

## API Endpoints

### Health and pipeline

- `GET /health`
- `GET /pipeline/status`

### Risk outputs

- `GET /risk/all`
- `GET /risk/top?n=3&order=highest`
- `GET /risk/{sector}`
- `GET /risk/history?sectors=Technology,Energy`
- `POST /risk/custom`

### Model metadata

- `GET /model/info`
- `GET /model/shap`

## Dashboard Features

- Sector regime heatmap
- Macro stress gauge
- Tariff exposure by sector
- Historical regime timeline
- Custom scenario simulator
- Latest sector stress snapshot

If fallback data is being used, the dashboard shows a warning banner instead of failing.

## Model Artifacts

Training produces:

- `model/macrorisk_model.pkl`
- `model/model_info.pkl`
- `model/pred_bounds.pkl`
- `model/shap_summary.png`

## Typical Workflow

### Refresh everything

```bash
python run_pipeline.py
```

### Start the API

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Start the dashboard

```bash
streamlit run dashboard\app.py
```

## Notes

- The dependency file in this repo is named `requirement.txt`
- Streamlit should be started after the API is available for the cleanest first load
- If the dashboard was opened before the API came up, refresh the page once after the API starts

## Why This Project Stands Out

- It treats macro risk as a **regime detection** problem instead of a fake precision forecasting problem
- It combines economics, climate shocks, and policy exposure into one scoring workflow
- It is demo-ready even on a fresh machine with no cached artifacts
- It includes both a usable API surface and a polished decision-support dashboard

## License

This project is provided for educational and demonstration use.
