import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

TARGET_COL = "target_4w_return"
BASE_FEATURE_COLS = [
    "yield_curve",
    "unemployment",
    "cpi",
    "fed_rate",
    "pmi",
    "retail_sales",
    "disaster_count",
    "climate_damage_billions",
    "tariff_exposure_score",
]
HOLDOUT_FRACTION = 0.2
CV_SPLITS = 5

os.makedirs("model", exist_ok=True)


def build_feature_matrix(df):
    constant_features = [
        col for col in BASE_FEATURE_COLS if col in df.columns and df[col].nunique(dropna=False) <= 1
    ]
    usable_base_features = [col for col in BASE_FEATURE_COLS if col not in constant_features]

    sector_dummies = pd.get_dummies(df["sector"], prefix="sector", dtype=int)
    X = pd.concat([df[usable_base_features], sector_dummies], axis=1)
    feature_cols = list(X.columns)

    print(f"Using base features: {usable_base_features}")
    if constant_features:
        print(f"Dropping constant features: {constant_features}")
    print(f"Using sector dummy columns: {list(sector_dummies.columns)}")

    return X, feature_cols, usable_base_features, list(sector_dummies.columns)


def make_models():
    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=1,
    )
    xgb_model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        objective="reg:squarederror",
        verbosity=0,
    )
    return {"RandomForest": rf, "XGBoost": xgb_model}


def evaluate_with_date_cv(df, X, y):
    trainval_unique_dates = np.array(sorted(df["date"].unique()))
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    scores = {name: [] for name in make_models().keys()}

    print(f"\nRunning date-based TimeSeriesSplit cross-validation ({CV_SPLITS} folds)...")

    for fold, (train_date_idx, test_date_idx) in enumerate(tscv.split(trainval_unique_dates), start=1):
        train_dates = set(trainval_unique_dates[train_date_idx])
        test_dates = set(trainval_unique_dates[test_date_idx])

        train_mask = df["date"].isin(train_dates)
        test_mask = df["date"].isin(test_dates)

        X_train, X_test = X.loc[train_mask], X.loc[test_mask]
        y_train, y_test = y.loc[train_mask], y.loc[test_mask]

        fold_results = []
        for name, model in make_models().items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            scores[name].append(mae)
            fold_results.append(f"{name} MAE: {mae:.4f}")

        print(f"  Fold {fold}: " + " | ".join(fold_results))

    print("\nCV Results:")
    for name, values in scores.items():
        print(f"  {name:<12} avg MAE: {np.mean(values):.4f} +/- {np.std(values):.4f}")

    best_name = min(scores, key=lambda name: np.mean(scores[name]))
    print(f"\nBest CV model: {best_name}")
    return best_name, scores


def main():
    print("Loading master dataset...")
    df = pd.read_csv("data/master_dataset.csv", parse_dates=["date"])
    df = df.sort_values(["date", "sector"]).reset_index(drop=True)

    print(
        f"Loaded: {df.shape} | Date range: "
        f"{df['date'].min().date()} -> {df['date'].max().date()}"
    )
    print(f"Sectors: {sorted(df['sector'].unique())}")

    X, feature_cols, usable_base_features, sector_feature_cols = build_feature_matrix(df)
    y = df[TARGET_COL]

    unique_dates = np.array(sorted(df["date"].unique()))
    holdout_date_count = max(1, int(len(unique_dates) * HOLDOUT_FRACTION))
    holdout_dates = set(unique_dates[-holdout_date_count:])
    trainval_dates = set(unique_dates[:-holdout_date_count])

    trainval_mask = df["date"].isin(trainval_dates)
    holdout_mask = df["date"].isin(holdout_dates)

    trainval_df = df.loc[trainval_mask].copy()
    X_trainval = X.loc[trainval_mask].copy()
    y_trainval = y.loc[trainval_mask].copy()
    X_holdout = X.loc[holdout_mask].copy()
    y_holdout = y.loc[holdout_mask].copy()

    print(
        f"\nTrain/validation dates: {trainval_df['date'].min().date()} -> "
        f"{trainval_df['date'].max().date()} ({trainval_df['date'].nunique()} dates)"
    )
    print(
        f"Holdout dates: {df.loc[holdout_mask, 'date'].min().date()} -> "
        f"{df.loc[holdout_mask, 'date'].max().date()} ({df.loc[holdout_mask, 'date'].nunique()} dates)"
    )

    best_name, cv_scores = evaluate_with_date_cv(trainval_df, X_trainval, y_trainval)

    print("\nTraining holdout-evaluation model...")
    eval_model = make_models()[best_name]
    eval_model.fit(X_trainval, y_trainval)
    holdout_preds = eval_model.predict(X_holdout)

    holdout_mae = mean_absolute_error(y_holdout, holdout_preds)
    holdout_r2 = r2_score(y_holdout, holdout_preds)

    print("\nHoldout Evaluation (future dates only):")
    print(f"  MAE: {holdout_mae:.4f}")
    print(f"  R^2: {holdout_r2:.4f}")

    print("\nTraining final production model on full dataset...")
    final_model = make_models()[best_name]
    final_model.fit(X, y)

    with open("model/macrorisk_model.pkl", "wb") as f:
        pickle.dump(final_model, f)

    model_info = {
        "target_col": TARGET_COL,
        "feature_columns": feature_cols,
        "base_feature_columns": usable_base_features,
        "sector_feature_columns": sector_feature_cols,
        "cv_scores": cv_scores,
        "best_model": best_name,
        "holdout_mae": float(holdout_mae),
        "holdout_r2": float(holdout_r2),
    }
    with open("model/model_info.pkl", "wb") as f:
        pickle.dump(model_info, f)

    all_preds = final_model.predict(X)
    bounds = {"min": float(all_preds.min()), "max": float(all_preds.max())}
    with open("model/pred_bounds.pkl", "wb") as f:
        pickle.dump(bounds, f)

    print("Saved model artifacts:")
    print("  - model/macrorisk_model.pkl")
    print("  - model/model_info.pkl")
    print("  - model/pred_bounds.pkl")

    print("\nComputing SHAP summary plot...")
    shap_sample = X.sample(n=min(500, len(X)), random_state=42)
    try:
        mpl_config_dir = Path("model") / ".mplconfig"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_config_dir.resolve())

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        explainer = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(shap_sample)
        shap.summary_plot(
            shap_values,
            shap_sample,
            feature_names=feature_cols,
            show=False,
        )
        plt.tight_layout()
        plt.savefig("model/shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved model/shap_summary.png")
    except Exception as exc:
        print(f"Skipping SHAP plot because explainability failed: {exc}")

    print("\nSample risk scores by sector (latest date):")
    latest_date = df["date"].max()
    latest_rows = df[df["date"] == latest_date].copy()
    latest_X = X.loc[latest_rows.index]
    latest_preds = final_model.predict(latest_X)

    min_pred, max_pred = bounds["min"], bounds["max"]
    risk_scores = 100 - ((latest_preds - min_pred) / (max_pred - min_pred + 1e-9) * 100)

    latest_rows["risk_score"] = np.round(risk_scores, 1)
    latest_rows["predicted_4w_return"] = np.round(latest_preds, 4)

    print(
        latest_rows[["sector", "risk_score", "predicted_4w_return"]]
        .sort_values("risk_score", ascending=False)
        .to_string(index=False)
    )

    print("\nTraining complete. Next step: wire the model into the API/dashboard.")


if __name__ == "__main__":
    main()
