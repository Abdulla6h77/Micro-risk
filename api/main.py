from __future__ import annotations

import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from run_pipeline import ensure_pipeline, load_pipeline_status


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "macrorisk_model.pkl"
MODEL_INFO_PATH = PROJECT_ROOT / "model" / "model_info.pkl"
PRED_BOUNDS_PATH = PROJECT_ROOT / "model" / "pred_bounds.pkl"
MASTER_DATASET_PATH = PROJECT_ROOT / "data" / "master_dataset.csv"
TARIFF_EXPOSURE_PATH = PROJECT_ROOT / "data" / "tariff_exposure.csv"
SHAP_IMAGE_PATH = PROJECT_ROOT / "model" / "shap_summary.png"

SECTORS = [
    "ConsumerDisc",
    "ConsumerStap",
    "Energy",
    "Financials",
    "Healthcare",
    "Industrials",
    "Materials",
    "RealEstate",
    "Technology",
    "Utilities",
]
BASE_FEATURES = [
    "yield_curve",
    "unemployment",
    "cpi",
    "fed_rate",
    "pmi",
    "retail_sales",
    "tariff_exposure_score",
]
INTERPRETATION_TEXT = "Macro conditions suggest abnormal stress regime"


class CustomRiskRequest(BaseModel):
    sector: str
    yield_curve: float
    unemployment: float
    cpi: float
    fed_rate: float
    pmi: float
    retail_sales: float
    tariff_exposure_score: float = Field(default=0.0)


class ModelArtifacts:
    def __init__(self) -> None:
        self.model = None
        self.model_info: dict[str, Any] = {}
        self.pred_bounds: dict[str, float] = {}
        self.master_df = pd.DataFrame()
        self.latest_snapshot = pd.DataFrame()
        self.feature_columns: list[str] = []
        self.base_feature_columns: list[str] = []
        self.sector_feature_columns: list[str] = []
        self.historical_medians: pd.Series | None = None
        self.latest_scores: list[dict[str, Any]] = []
        self.history_df = pd.DataFrame()
        self.startup_error: str | None = None

    def load(self) -> None:
        with MODEL_PATH.open("rb") as f:
            self.model = pickle.load(f)
        with MODEL_INFO_PATH.open("rb") as f:
            self.model_info = pickle.load(f)
        with PRED_BOUNDS_PATH.open("rb") as f:
            self.pred_bounds = pickle.load(f)

        self.master_df = pd.read_csv(MASTER_DATASET_PATH, parse_dates=["date"]).sort_values(
            ["date", "sector"]
        )
        self.latest_snapshot = self.master_df[
            self.master_df["date"] == self.master_df["date"].max()
        ].copy()
        self.feature_columns = list(self.model_info.get("feature_columns", []))
        self.base_feature_columns = list(self.model_info.get("base_feature_columns", []))
        self.sector_feature_columns = list(self.model_info.get("sector_feature_columns", []))
        self.historical_medians = self.master_df[self.base_feature_columns].median()
        self.latest_scores = []
        self.history_df = pd.DataFrame()

    def build_cached_scores(self) -> None:
        if self.latest_snapshot.empty:
            self.latest_scores = []
            self.history_df = pd.DataFrame()
            return

        feature_frame = self.master_df[self.base_feature_columns].copy()
        sector_dummies = pd.get_dummies(self.master_df["sector"], prefix="sector", dtype=int)
        feature_frame = pd.concat([feature_frame, sector_dummies], axis=1)
        feature_frame = feature_frame.reindex(columns=self.feature_columns, fill_value=0.0)

        raw_predictions = self.model.predict(feature_frame)
        min_pred = self.pred_bounds.get("min", 0.0)
        max_pred = self.pred_bounds.get("max", 1.0)
        denominator = (max_pred - min_pred) or 1e-9
        risk_scores = 100 - ((raw_predictions - min_pred) / denominator * 100)
        risk_scores = risk_scores.clip(0.0, 100.0)

        history_df = self.master_df[["date", "sector"] + self.base_feature_columns].copy()
        history_df["timestamp"] = history_df["date"].dt.strftime("%Y-%m-%d")
        history_df["regime_deviation"] = pd.Series(raw_predictions).round(4)
        history_df["risk_score"] = pd.Series(risk_scores).round(2)
        history_df["risk_label"] = history_df["risk_score"].apply(get_risk_label)
        history_df["interpretation"] = INTERPRETATION_TEXT
        history_df["primary_driver"] = history_df[self.base_feature_columns].apply(
            lambda row: fallback_primary_driver(row.to_dict()),
            axis=1,
        )

        most_affected_by_date = (
            history_df.loc[history_df.groupby("timestamp")["risk_score"].idxmax(), ["timestamp", "sector"]]
            .rename(columns={"sector": "most_affected_sector"})
        )
        history_df = history_df.merge(most_affected_by_date, on="timestamp", how="left")

        self.history_df = history_df[
            [
                "sector",
                "risk_score",
                "regime_deviation",
                "risk_label",
                "primary_driver",
                "most_affected_sector",
                "timestamp",
                "interpretation",
            ]
        ].copy()

        latest_timestamp = self.latest_snapshot["date"].max().strftime("%Y-%m-%d")
        latest_history = self.history_df[self.history_df["timestamp"] == latest_timestamp].copy()
        self.latest_scores = latest_history.to_dict(orient="records")


artifacts = ModelArtifacts()
app = FastAPI(title="MacroRisk API", version="1.0.0")


@app.on_event("startup")
def startup_event() -> None:
    try:
        if not (MODEL_PATH.exists() and MODEL_INFO_PATH.exists() and PRED_BOUNDS_PATH.exists()):
            ensure_pipeline()
        artifacts.load()
        artifacts.build_cached_scores()
        artifacts.startup_error = None
    except Exception as exc:
        artifacts.startup_error = str(exc)
        artifacts.model = None
        artifacts.model_info = {}
        artifacts.pred_bounds = {}
        artifacts.master_df = pd.DataFrame()
        artifacts.latest_snapshot = pd.DataFrame()
        artifacts.latest_scores = []
        artifacts.history_df = pd.DataFrame()


def get_risk_label(score: float) -> str:
    if score < 25:
        return "Normal"
    if score < 50:
        return "Elevated"
    if score < 75:
        return "High"
    return "Critical"


def validate_sector(sector: str) -> str:
    if sector not in SECTORS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown sector '{sector}'. Expected one of: {', '.join(SECTORS)}",
        )
    return sector


def build_feature_row(base_values: dict[str, float], sector: str) -> pd.DataFrame:
    row = {feature: float(base_values[feature]) for feature in artifacts.base_feature_columns}
    for dummy_col in artifacts.sector_feature_columns:
        dummy_sector = dummy_col.replace("sector_", "", 1)
        row[dummy_col] = 1 if dummy_sector == sector else 0

    feature_df = pd.DataFrame([row])
    return feature_df.reindex(columns=artifacts.feature_columns, fill_value=0.0)


def normalize_risk_score(raw_prediction: float) -> float:
    min_pred = artifacts.pred_bounds.get("min", 0.0)
    max_pred = artifacts.pred_bounds.get("max", 1.0)
    denominator = (max_pred - min_pred) or 1e-9
    risk_score = 100 - ((raw_prediction - min_pred) / denominator * 100)
    return float(max(0.0, min(100.0, risk_score)))


def fallback_primary_driver(base_values: dict[str, float]) -> str:
    deviations = {}
    medians = artifacts.historical_medians if artifacts.historical_medians is not None else pd.Series(dtype=float)
    for feature in artifacts.base_feature_columns:
        median_value = float(medians.get(feature, 0.0))
        deviations[feature] = abs(float(base_values[feature]) - median_value)

    if not deviations:
        return "yield_curve"
    return max(deviations, key=deviations.get)


def get_primary_driver(feature_row: pd.DataFrame, base_values: dict[str, float]) -> str:
    return fallback_primary_driver(base_values)


def base_values_from_row(row: pd.Series) -> dict[str, float]:
    return {feature: float(row[feature]) for feature in artifacts.base_feature_columns}


def score_sector(base_values: dict[str, float], sector: str, timestamp: str | None = None) -> dict[str, Any]:
    feature_row = build_feature_row(base_values, sector)
    raw_prediction = float(artifacts.model.predict(feature_row)[0])
    risk_score = normalize_risk_score(raw_prediction)
    primary_driver = get_primary_driver(feature_row, base_values)

    return {
        "sector": sector,
        "risk_score": round(risk_score, 2),
        "regime_deviation": round(raw_prediction, 4),
        "risk_label": get_risk_label(risk_score),
        "primary_driver": primary_driver,
        "timestamp": timestamp,
        "interpretation": INTERPRETATION_TEXT,
    }


def score_all_sectors(base_values: dict[str, float], timestamp: str | None = None) -> list[dict[str, Any]]:
    results = [score_sector(base_values, sector, timestamp=timestamp) for sector in SECTORS]
    most_affected = max(results, key=lambda item: item["risk_score"])["sector"]
    for result in results:
        result["most_affected_sector"] = most_affected
    return results


def latest_row_for_sector(sector: str) -> pd.Series:
    validate_sector(sector)
    sector_rows = artifacts.latest_snapshot[artifacts.latest_snapshot["sector"] == sector]
    if sector_rows.empty:
        raise HTTPException(status_code=404, detail=f"No latest snapshot found for sector '{sector}'")
    return sector_rows.iloc[0]


def ensure_artifacts_ready() -> None:
    if artifacts.startup_error:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifacts are unavailable. Startup failed: {artifacts.startup_error}",
        )
    if artifacts.model is None or artifacts.latest_snapshot.empty:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded")


@app.get("/health")
def health() -> dict[str, Any]:
    healthy = artifacts.model is not None and artifacts.startup_error is None
    return {
        "status": "healthy" if healthy else "degraded",
        "model_loaded": artifacts.model is not None,
        "startup_error": artifacts.startup_error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/pipeline/status")
def pipeline_status() -> dict[str, Any]:
    status = load_pipeline_status()
    fallback_sources = status.get("fallback_sources", [])
    return {
        "pipeline_complete": bool(status.get("pipeline_complete")),
        "master_dataset_exists": MASTER_DATASET_PATH.exists(),
        "model_artifacts_exist": all(
            path.exists() for path in [MODEL_PATH, MODEL_INFO_PATH, PRED_BOUNDS_PATH]
        ),
        "used_fallbacks": bool(status.get("used_fallbacks")),
        "fallback_sources": fallback_sources,
        "is_fallback_data": bool(fallback_sources),
        "sources": status.get("sources", {}),
        "last_fetch_date": status.get("last_fetch_date"),
        "pipeline_completed_at": status.get("pipeline_completed_at"),
        "message": status.get("message"),
    }


@app.get("/risk/all")
def get_all_risk() -> dict[str, Any]:
    ensure_artifacts_ready()
    if not artifacts.latest_scores:
        raise HTTPException(status_code=503, detail="Latest risk snapshot is not available")

    latest_date = artifacts.latest_snapshot["date"].max()
    timestamp = latest_date.strftime("%Y-%m-%d")
    sectors = artifacts.latest_scores
    most_affected = max(sectors, key=lambda item: item["risk_score"])["sector"]
    return {
        "sectors": sectors,
        "most_affected_sector": most_affected,
        "count": len(sectors),
        "timestamp": timestamp,
    }


@app.get("/risk/top")
def get_top_risk(
    n: int = Query(default=3, ge=1, le=len(SECTORS)),
    order: str = Query(default="highest", pattern="^(highest|lowest)$"),
) -> dict[str, Any]:
    ensure_artifacts_ready()
    if not artifacts.latest_scores:
        raise HTTPException(status_code=503, detail="Latest risk snapshot is not available")

    latest_date = artifacts.latest_snapshot["date"].max()
    timestamp = latest_date.strftime("%Y-%m-%d")
    sectors = artifacts.latest_scores
    most_affected = max(sectors, key=lambda item: item["risk_score"])["sector"]

    reverse = order == "highest"
    selected = sorted(sectors, key=lambda item: item["risk_score"], reverse=reverse)[:n]
    return {
        "sectors": selected,
        "most_affected_sector": most_affected,
        "count": len(selected),
        "timestamp": timestamp,
    }


@app.post("/risk/custom")
def get_custom_risk(payload: CustomRiskRequest) -> dict[str, Any]:
    ensure_artifacts_ready()
    sector = validate_sector(payload.sector)
    base_values = {feature: float(getattr(payload, feature)) for feature in artifacts.base_feature_columns}
    all_scores = score_all_sectors(
        base_values,
        timestamp=datetime.now(timezone.utc).date().isoformat(),
    )
    result = next(item for item in all_scores if item["sector"] == sector)
    return result


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    ensure_artifacts_ready()
    cv_scores = artifacts.model_info.get("cv_scores", {})
    best_model_name = artifacts.model_info.get("best_model", "Unknown")
    best_cv_values = cv_scores.get(best_model_name, [])
    cv_mae = float(sum(best_cv_values) / len(best_cv_values)) if best_cv_values else None
    last_trained = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime, tz=timezone.utc).date().isoformat()

    return {
        "model_type": best_model_name,
        "framework": "Macro Regime Detection",
        "cv_mae": cv_mae,
        "holdout_r2": artifacts.model_info.get("holdout_r2"),
        "interpretation": (
            "Negative R² confirms 4-week market returns are dominated by noise. "
            "Model detects macro anomalies, not directional forecasts."
        ),
        "primary_use": "Identify sectors experiencing abnormal macro stress conditions",
        "features": artifacts.base_feature_columns,
        "sectors": SECTORS,
        "last_trained": last_trained,
    }


@app.get("/model/shap")
def get_shap_image() -> FileResponse:
    ensure_artifacts_ready()
    if not SHAP_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="SHAP summary image is not available")
    return FileResponse(SHAP_IMAGE_PATH, media_type="image/png")


@app.get("/risk/history")
def get_risk_history(sectors: str = Query(..., description="Comma-separated sectors")) -> dict[str, Any]:
    ensure_artifacts_ready()
    selected_sectors = [validate_sector(sector.strip()) for sector in sectors.split(",") if sector.strip()]
    if not selected_sectors:
        raise HTTPException(status_code=400, detail="At least one sector must be provided")

    if artifacts.history_df.empty:
        raise HTTPException(status_code=503, detail="Historical risk timeline is not available")

    records = (
        artifacts.history_df[artifacts.history_df["sector"].isin(selected_sectors)]
        .sort_values(["timestamp", "sector"])
        .to_dict(orient="records")
    )

    most_affected = None
    if artifacts.latest_scores:
        most_affected = max(artifacts.latest_scores, key=lambda item: item["risk_score"])["sector"]

    return {
        "history": records,
        "sectors": selected_sectors,
        "most_affected_sector": most_affected,
    }


@app.get("/risk/{sector}")
def get_sector_risk(sector: str) -> dict[str, Any]:
    ensure_artifacts_ready()
    row = latest_row_for_sector(validate_sector(sector))
    timestamp = row["date"].strftime("%Y-%m-%d")
    base_values = base_values_from_row(row)
    all_scores = score_all_sectors(base_values, timestamp=timestamp)
    result = next(item for item in all_scores if item["sector"] == sector)
    return result


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api.main:app", host=host, port=port, reload=False)
