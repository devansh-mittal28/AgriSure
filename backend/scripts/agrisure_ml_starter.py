"""
AgriSure ML Starter (regression-first -> severe loss probability)

Why this design?
- The official catastrophic target (>30% below prior 10y mean) is extremely rare
  in the current 3-county dataset.
- Train a regression model on yield_anomaly_ratio, then convert to P(severe loss)
  using residual uncertainty.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# NEW: Module 3 financial optimization
from financial_optimizer import build_module3_financial_optimization


# ----------------------------
# Paths
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (BASE_DIR / "../data/processed/agrisure_training_panel_complete_years.csv").resolve()


# ----------------------------
# Features / target
# ----------------------------
NUM_FEATURES = [
    "mean_yield_10y_prior",
    "yield_std_dev_10y_prior",
    "yield_cv_10y_prior",
    "climate_volatility_index",
    "annual_prcp_total",
    "annual_prcp_var",
    "annual_tavg_mean",
    "annual_tavg_var",
    "grow_prcp_total",
    "grow_prcp_std",
    "grow_tavg_mean",
    "grow_tavg_std",
    "grow_heat_days",
    "grow_dry_days",
    "heavy_rain_days_total",
    "dry_days_total",
    "heat_days_total",
    "freeze_days_total",
    "historical_loss_ratio",
]

CAT_FEATURES = ["county", "crop_type"]
TARGET = "target_yield_anomaly_regression"


# ----------------------------
# Model pipeline
# ----------------------------
def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                NUM_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_FEATURES,
            ),
        ]
    )

    model = XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        random_state=42,
        objective="reg:squarederror",
    )

    return Pipeline([("pre", pre), ("model", model)])


# ----------------------------
# Validation / training
# ----------------------------
def fit_time_split_oof(df: pd.DataFrame) -> Tuple[pd.DataFrame, Pipeline]:
    """
    Expanding-window validation by year:
    train on years < y, predict on year y
    """
    df = df.sort_values("year").reset_index(drop=True).copy()
    years = sorted(df["year"].dropna().unique())
    df["pred_anomaly"] = np.nan

    for y in years:
        train = df[df["year"] < y]
        valid = df[df["year"] == y]

        # Need enough history before validating
        if train["year"].nunique() < 6 or valid.empty:
            continue

        pipe = build_pipeline()
        pipe.fit(train[NUM_FEATURES + CAT_FEATURES], train[TARGET])
        df.loc[valid.index, "pred_anomaly"] = pipe.predict(valid[NUM_FEATURES + CAT_FEATURES])

    # Final fit on all rows
    final_pipe = build_pipeline()
    final_pipe.fit(df[NUM_FEATURES + CAT_FEATURES], df[TARGET])

    return df, final_pipe


def estimate_residual_sigma(oof_df: pd.DataFrame) -> float:
    """
    Robust residual spread estimate for mapping regression prediction -> probability.
    """
    tmp = oof_df.dropna(subset=["pred_anomaly", TARGET]).copy()
    if tmp.empty:
        return 0.10

    residual = tmp[TARGET] - tmp["pred_anomaly"]

    # Robust sigma via MAD; fallback to std
    mad = np.median(np.abs(residual - np.median(residual)))
    sigma = 1.4826 * mad if mad > 0 else float(residual.std(ddof=1))

    # Floor to avoid overconfident probabilities
    return float(max(sigma, 0.03))


# ----------------------------
# Inference helpers
# ----------------------------
def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def predict_payload(model: Pipeline, sigma: float, row: Dict) -> Dict:
    """
    row should contain all feature columns in NUM_FEATURES + CAT_FEATURES.
    Predicts yield anomaly ratio, then maps to severe-loss probability.
    Severe loss threshold (official): anomaly < 0.70
    """
    X = pd.DataFrame([row])
    mu = float(model.predict(X[NUM_FEATURES + CAT_FEATURES])[0])

    # P(Y_anomaly < 0.70) using normal approximation around prediction
    z = (0.70 - mu) / sigma
    severe_prob = float(normal_cdf(z))

    # Badge thresholds (tune later)
    if severe_prob < 0.15:
        badge = "Low"
    elif severe_prob < 0.35:
        badge = "Elevated"
    else:
        badge = "Severe"

    # UI tower histogram (7 normalized heights centered near predicted anomaly)
    bins = np.array([0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15])
    heights = np.exp(-0.5 * ((bins - mu) / sigma) ** 2)
    if heights.max() > 0:
        heights = heights / heights.max()

    return {
        "predicted_yield_anomaly_ratio": round(mu, 4),
        "severe_loss_probability": round(severe_prob, 4),
        "risk_level_badge": badge,
        "risk_tower_histogram": heights.round(4).tolist(),
    }


# ----------------------------
# Optional: full frontend-like payload builder (Module 1 + 2 + 3)
# ----------------------------
def build_full_demo_payload(example_row: Dict, risk: Dict, acreage: float = 120.0) -> Dict:
    # Module 1
    module1 = {
        "mean_yield": round(float(example_row["mean_yield_10y_prior"]), 4)
        if pd.notna(example_row.get("mean_yield_10y_prior"))
        else None,
        "yield_std_dev": round(float(example_row["yield_std_dev_10y_prior"]), 4)
        if pd.notna(example_row.get("yield_std_dev_10y_prior"))
        else None,
        "climate_volatility_index": round(float(example_row["climate_volatility_index"]), 4)
        if pd.notna(example_row.get("climate_volatility_index"))
        else None,
        "historical_loss_ratio": round(float(example_row["historical_loss_ratio"]), 4)
        if pd.notna(example_row.get("historical_loss_ratio"))
        else None,
    }

    # Module 3
    module3 = build_module3_financial_optimization(
        severe_loss_probability=risk["severe_loss_probability"],
        acreage=acreage,  # frontend input in real app
        mean_yield=float(example_row["mean_yield_10y_prior"])
        if pd.notna(example_row.get("mean_yield_10y_prior"))
        else 0.0,
        crop_type=str(example_row.get("crop_type", "")).lower(),
        predicted_yield_anomaly_ratio=risk["predicted_yield_anomaly_ratio"],
        historical_loss_ratio=float(example_row["historical_loss_ratio"])
        if pd.notna(example_row.get("historical_loss_ratio"))
        else None,
        climate_volatility_index=float(example_row["climate_volatility_index"])
        if pd.notna(example_row.get("climate_volatility_index"))
        else None,
    )

    return {
        "local_context": module1,
        "risk_signal": risk,
        "financial_optimization": module3,
    }


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data file not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = df[df[TARGET].notna()].copy()

    # Train + OOF validation
    oof_df, final_model = fit_time_split_oof(df)
    sigma = estimate_residual_sigma(oof_df)

    eval_df = oof_df.dropna(subset=["pred_anomaly", TARGET]).copy()
    if not eval_df.empty:
        mae = mean_absolute_error(eval_df[TARGET], eval_df["pred_anomaly"])
        print("OOF rows:", len(eval_df))
        print("OOF MAE (yield anomaly ratio):", round(float(mae), 4))
    else:
        print("OOF rows: 0")
        print("OOF MAE (yield anomaly ratio): N/A")

    print("Residual sigma for probability mapping:", round(sigma, 4))

    # Example row (replace later with engineered frontend row)
    example_row = df.iloc[-1].to_dict()
    example_features = {k: example_row[k] for k in (NUM_FEATURES + CAT_FEATURES)}

    # Module 2 (Risk Signal)
    risk = predict_payload(final_model, sigma, example_features)

    print("\nModule 2 (Risk Signal):")
    print(risk)

    # Module 3 (Financial Optimization)
    module3 = build_module3_financial_optimization(
        severe_loss_probability=risk["severe_loss_probability"],
        acreage=120,  # TODO: frontend input
        mean_yield=float(example_row["mean_yield_10y_prior"])
        if pd.notna(example_row.get("mean_yield_10y_prior"))
        else 0.0,
        crop_type=str(example_row.get("crop_type", "")).lower(),
        predicted_yield_anomaly_ratio=risk["predicted_yield_anomaly_ratio"],
        historical_loss_ratio=float(example_row["historical_loss_ratio"])
        if pd.notna(example_row.get("historical_loss_ratio"))
        else None,
        climate_volatility_index=float(example_row["climate_volatility_index"])
        if pd.notna(example_row.get("climate_volatility_index"))
        else None,
    )

    print("\nModule 3 (Financial Optimization):")
    print(module3)

    # Optional: print full frontend-style payload (Module 1 + 2 + 3)
    full_payload = build_full_demo_payload(example_row, risk, acreage=120)

    print("\nFull Demo Payload (Module 1 + 2 + 3):")
    print(full_payload)