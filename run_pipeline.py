from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from data.fallback_data import (
    SECTOR_ETFS,
    generate_fallback_edgar,
    generate_fallback_fred,
    generate_fallback_noaa,
    generate_fallback_stocks,
)
from data.fetch_edgar import get_tariff_exposure_by_sector
from data.fetch_fred import fetch_recession_indicators
from data.fetch_noaa import fetch_weather_disasters
from data.fetch_stocks import fetch_sector_performance
from data.merge_features import load_and_merge_all
from model.train_model import main as train_model_main


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model"

FRED_PATH = DATA_DIR / "fred_indicators.csv"
STOCKS_PATH = DATA_DIR / "sector_stocks.csv"
NOAA_PATH = DATA_DIR / "noaa_disasters.csv"
EDGAR_PATH = DATA_DIR / "tariff_exposure.csv"
MASTER_DATASET_PATH = DATA_DIR / "master_dataset.csv"
PIPELINE_STATUS_PATH = DATA_DIR / "pipeline_status.json"

MODEL_PATH = MODEL_DIR / "macrorisk_model.pkl"
MODEL_INFO_PATH = MODEL_DIR / "model_info.pkl"
PRED_BOUNDS_PATH = MODEL_DIR / "pred_bounds.pkl"
SHAP_IMAGE_PATH = MODEL_DIR / "shap_summary.png"

REQUIRED_MODEL_ARTIFACTS = [MODEL_PATH, MODEL_INFO_PATH, PRED_BOUNDS_PATH]
REQUIRED_FRED_COLUMNS = ["yield_curve", "unemployment", "cpi", "fed_rate", "pmi", "retail_sales"]
EXPECTED_STOCK_SECTORS = list(SECTOR_ETFS)
NOAA_COLUMNS = ["name", "year", "start_date", "end_date", "disaster_type", "cost_billions", "deaths"]
EDGAR_COLUMNS = ["sector", "tariff_mention_count", "tariff_exposure_score"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_pipeline_status(status: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")


def load_pipeline_status() -> dict[str, Any]:
    if PIPELINE_STATUS_PATH.exists():
        try:
            return json.loads(PIPELINE_STATUS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    dataset_mtime = MASTER_DATASET_PATH.stat().st_mtime if MASTER_DATASET_PATH.exists() else None
    return {
        "pipeline_complete": MASTER_DATASET_PATH.exists(),
        "used_fallbacks": False,
        "fallback_sources": [],
        "sources": {},
        "last_fetch_date": (
            datetime.fromtimestamp(dataset_mtime, tz=timezone.utc).isoformat() if dataset_mtime else None
        ),
        "master_dataset_exists": MASTER_DATASET_PATH.exists(),
        "model_artifacts_exist": all(path.exists() for path in REQUIRED_MODEL_ARTIFACTS),
    }


def model_artifacts_exist() -> bool:
    return all(path.exists() for path in REQUIRED_MODEL_ARTIFACTS)


def write_fred_output(df: pd.DataFrame) -> None:
    output = df.copy()
    if "date" in output.columns:
        output["date"] = pd.to_datetime(output["date"])
        output = output.set_index("date")
    output.to_csv(FRED_PATH)


def _stocks_long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["date"] = pd.to_datetime(output["date"])

    wide = output[["date"]].drop_duplicates().sort_values("date").reset_index(drop=True)
    close_columns = [f"{ticker}_close" for ticker in SECTOR_ETFS.values()]
    close_by_date = output.groupby("date", as_index=False)[close_columns].first()
    wide = wide.merge(close_by_date, on="date", how="left")

    for sector, ticker in SECTOR_ETFS.items():
        sector_slice = output.loc[output["sector"] == sector, ["date", "target_4w_return"]].rename(
            columns={"target_4w_return": f"{sector}_4w_return"}
        )
        wide = wide.merge(sector_slice, on="date", how="left")
        wide[sector] = wide[f"{ticker}_close"]

    wide = wide.sort_values("date").set_index("date")
    ordered_columns: list[str] = []
    for sector in EXPECTED_STOCK_SECTORS:
        ordered_columns.append(sector)
    for sector in EXPECTED_STOCK_SECTORS:
        ordered_columns.append(f"{sector}_4w_return")
    return wide[[*ordered_columns]]


def write_stocks_output(df: pd.DataFrame) -> None:
    output = df.copy()
    if {"date", "sector", "target_4w_return"}.issubset(output.columns):
        output = _stocks_long_to_wide(output)
    else:
        if "date" in output.columns:
            output["date"] = pd.to_datetime(output["date"])
            output = output.set_index("date")
    output.to_csv(STOCKS_PATH)


def write_noaa_output(df: pd.DataFrame) -> None:
    output = df.copy()
    for column in ["start_date", "end_date"]:
        if column in output.columns:
            output[column] = pd.to_datetime(output[column], errors="coerce")
    output.to_csv(NOAA_PATH, index=False)


def write_edgar_output(df: pd.DataFrame) -> None:
    df.to_csv(EDGAR_PATH, index=False)


def _read_cached_csv(path: Path, read_kwargs: dict[str, Any] | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **(read_kwargs or {}))
    except Exception:
        return None


def _valid_fred(df: pd.DataFrame | None) -> bool:
    return df is not None and not df.empty and set(REQUIRED_FRED_COLUMNS).issubset(df.columns)


def _valid_stocks(df: pd.DataFrame | None) -> bool:
    if df is None or df.empty:
        return False
    required = {sector for sector in EXPECTED_STOCK_SECTORS} | {
        f"{sector}_4w_return" for sector in EXPECTED_STOCK_SECTORS
    }
    return required.issubset(df.columns)


def _valid_noaa(df: pd.DataFrame | None) -> bool:
    return df is not None and set(NOAA_COLUMNS).issubset(df.columns)


def _valid_edgar(df: pd.DataFrame | None) -> bool:
    return df is not None and not df.empty and set(EDGAR_COLUMNS).issubset(df.columns)


def _finalize_source_status(
    source_name: str,
    df: pd.DataFrame,
    used_fallback: bool,
    fallback_reason: str | None,
) -> dict[str, Any]:
    status = {
        "used_fallback": used_fallback,
        "status": "fallback" if used_fallback else "real",
        "rows": int(len(df)),
        "columns": list(df.columns),
        "fallback_reason": fallback_reason,
    }
    print(
        f"{'⚠️' if used_fallback else '✅'} {source_name.upper()} "
        f"{'fallback applied' if used_fallback else 'fetched successfully'} "
        f"({status['rows']} rows)"
    )
    return status


def fetch_fred_with_fallback(start_date: str, end_date: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    fallback_reason = None
    used_fallback = False
    df = pd.DataFrame()
    try:
        df = fetch_recession_indicators()
        if not df.empty:
            df = df.reset_index().rename(columns={df.index.name or "index": "date"})
        if df.empty or not set(REQUIRED_FRED_COLUMNS).issubset(df.columns):
            raise ValueError("FRED output missing required indicators")
    except Exception as exc:
        fallback_reason = str(exc)
        used_fallback = True
        cached = None
        if FRED_PATH.exists():
            try:
                cached = pd.read_csv(FRED_PATH, index_col=0, parse_dates=[0]).reset_index()
                cached = cached.rename(columns={cached.columns[0]: "date"})
            except Exception:
                cached = None
        if _valid_fred(cached):
            df = cached
        else:
            df = generate_fallback_fred(start_date, end_date)

    write_fred_output(df)
    return df, _finalize_source_status("fred", df, used_fallback, fallback_reason)


def fetch_stocks_with_fallback(start_date: str, end_date: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    fallback_reason = None
    used_fallback = False
    normalized = pd.DataFrame()
    try:
        df = fetch_sector_performance()
        if df.empty:
            raise ValueError("Stock fetch returned no rows")
        normalized = df.reset_index().rename(columns={df.index.name or "index": "date"})
        if not _valid_stocks(normalized):
            raise ValueError("Stock output missing expected sector or return columns")
    except Exception as exc:
        fallback_reason = str(exc)
        used_fallback = True
        cached = None
        if STOCKS_PATH.exists():
            try:
                cached = pd.read_csv(STOCKS_PATH, index_col=0, parse_dates=[0]).reset_index()
                cached = cached.rename(columns={cached.columns[0]: "date"})
            except Exception:
                cached = None
        if _valid_stocks(cached):
            normalized = cached
        else:
            normalized = generate_fallback_stocks(start_date, end_date)

    write_stocks_output(normalized)
    return normalized, _finalize_source_status("stocks", normalized, used_fallback, fallback_reason)


def fetch_noaa_with_fallback(start_date: str, end_date: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    fallback_reason = None
    used_fallback = False
    df = pd.DataFrame()
    try:
        df = fetch_weather_disasters(start_year=pd.Timestamp(start_date).year)
        if df.empty or not set(NOAA_COLUMNS).issubset(df.columns):
            raise ValueError("NOAA output missing disaster rows or required columns")
    except Exception as exc:
        fallback_reason = str(exc)
        used_fallback = True
        cached = _read_cached_csv(NOAA_PATH, {"parse_dates": ["start_date", "end_date"]})
        if _valid_noaa(cached):
            df = cached
        else:
            df = generate_fallback_noaa(start_date, end_date)

    write_noaa_output(df)
    return df, _finalize_source_status("noaa", df, used_fallback, fallback_reason)


def fetch_edgar_with_fallback() -> tuple[pd.DataFrame, dict[str, Any]]:
    fallback_reason = None
    used_fallback = False
    df = pd.DataFrame()
    try:
        df = get_tariff_exposure_by_sector()
        if df.empty or not set(EDGAR_COLUMNS).issubset(df.columns):
            raise ValueError("EDGAR output missing tariff exposure columns")
    except Exception as exc:
        fallback_reason = str(exc)
        used_fallback = True
        cached = _read_cached_csv(EDGAR_PATH)
        if _valid_edgar(cached):
            df = cached
        else:
            df = generate_fallback_edgar()

    write_edgar_output(df)
    return df, _finalize_source_status("edgar", df, used_fallback, fallback_reason)


def merge_master_dataset() -> pd.DataFrame:
    print("Merging feature tables into master dataset...")
    master_df = load_and_merge_all()
    if master_df.empty or not MASTER_DATASET_PATH.exists():
        raise FileNotFoundError("master_dataset.csv was not created by merge_features.py")
    return master_df


def train_model_artifacts() -> None:
    print("Training model artifacts...")
    train_model_main()
    if not model_artifacts_exist():
        raise FileNotFoundError("Required model artifacts were not created by train_model.py")


def run_pipeline(force_rebuild: bool = False) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    status = load_pipeline_status()
    existing_complete = MASTER_DATASET_PATH.exists() and model_artifacts_exist() and not force_rebuild
    if existing_complete:
        status.update(
            {
                "pipeline_complete": True,
                "master_dataset_exists": True,
                "model_artifacts_exist": True,
                "last_fetch_date": status.get("last_fetch_date")
                or datetime.fromtimestamp(MASTER_DATASET_PATH.stat().st_mtime, tz=timezone.utc).isoformat(),
                "pipeline_completed_at": utc_now_iso(),
                "message": "Existing artifacts found. Skipped fetch and training.",
            }
        )
        save_pipeline_status(status)
        print("✅ Pipeline complete")
        return status

    start_date = "2020-01-01"
    end_date = pd.Timestamp.utcnow().strftime("%Y-%m-%d")

    used_fallbacks: list[str] = []
    source_statuses: dict[str, Any] = {}

    if MASTER_DATASET_PATH.exists() and not force_rebuild:
        print("Master dataset already exists. Skipping fetch/merge and refreshing model artifacts only.")
        status["message"] = "Master dataset exists but model artifacts were incomplete. Re-trained model only."
    else:
        fetch_steps = [
            ("fred", lambda: fetch_fred_with_fallback(start_date, end_date)),
            ("stocks", lambda: fetch_stocks_with_fallback(start_date, end_date)),
            ("noaa", lambda: fetch_noaa_with_fallback(start_date, end_date)),
            ("edgar", fetch_edgar_with_fallback),
        ]

        for source_name, runner in fetch_steps:
            df, source_status = runner()
            source_statuses[source_name] = source_status
            if source_status["used_fallback"]:
                used_fallbacks.append(source_name)

        merge_master_dataset()

    if not MASTER_DATASET_PATH.exists():
        raise FileNotFoundError("Pipeline could not continue because data/master_dataset.csv is missing")

    if not model_artifacts_exist() or force_rebuild:
        train_model_artifacts()

    status.update(
        {
            "pipeline_complete": True,
            "used_fallbacks": bool(used_fallbacks) if source_statuses else bool(status.get("used_fallbacks")),
            "fallback_sources": used_fallbacks if source_statuses else status.get("fallback_sources", []),
            "sources": source_statuses or status.get("sources", {}),
            "last_fetch_date": utc_now_iso() if source_statuses else status.get("last_fetch_date"),
            "master_dataset_exists": True,
            "model_artifacts_exist": model_artifacts_exist(),
            "pipeline_completed_at": utc_now_iso(),
        }
    )

    if status["used_fallbacks"]:
        status["message"] = "Pipeline completed with fallbacks"
        print("⚠️ Pipeline completed with fallbacks")
    else:
        status["message"] = "Pipeline complete"
        print("✅ Pipeline complete")

    save_pipeline_status(status)
    return status


def ensure_pipeline() -> dict[str, Any]:
    if MASTER_DATASET_PATH.exists() and model_artifacts_exist():
        status = load_pipeline_status()
        status.update(
            {
                "pipeline_complete": True,
                "master_dataset_exists": True,
                "model_artifacts_exist": True,
            }
        )
        save_pipeline_status(status)
        return status
    return run_pipeline()


if __name__ == "__main__":
    run_pipeline()
