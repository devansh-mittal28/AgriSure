from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# Reuse your trained-pipeline helpers + model feature definitions
from agrisure_ml_starter import (
    DATA_PATH,
    NUM_FEATURES,
    CAT_FEATURES,
    TARGET,
    fit_time_split_oof,
    estimate_residual_sigma,
    predict_payload,
)
from financial_optimizer import build_module3_financial_optimization


# ----------------------------
# Paths
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = (BASE_DIR / "../data/processed").resolve()

TRAIN_PANEL_PATH = DATA_PATH  # ../data/processed/agrisure_training_panel_complete_years.csv
CLIMATE_YEAR_PATH = (PROCESSED_DIR / "agrisure_climate_county_year_features.csv").resolve()
MODELING_PANEL_ALL_PATH = (PROCESSED_DIR / "agrisure_modeling_panel_all.csv").resolve()

# Optional zip->county lookup file (recommended if you add it later)
ZIP_COUNTY_MAP_PATH = (PROCESSED_DIR / "zip_to_county_3county.csv").resolve()


# ----------------------------
# Small demo fallback zip map
# (extend this as needed)
# ----------------------------
DEMO_ZIP_TO_COUNTY = {
    # Dane County (examples)
    "53703": "Dane",
    "53704": "Dane",
    "53705": "Dane",
    "53706": "Dane",
    "53711": "Dane",
    "53713": "Dane",
    "53715": "Dane",
    "53562": "Dane",  # Middleton
    "53593": "Dane",  # Verona
    "53597": "Dane",  # Waunakee
    "53590": "Dane",  # Sun Prairie
    "53527": "Dane",  # Cottage Grove
    "53532": "Dane",  # DeForest
    "53558": "Dane",  # McFarland
    "53589": "Dane",  # Stoughton
    "53575": "Dane",  # Oregon

    # Jefferson County (examples)
    "53538": "Jefferson",  # Fort Atkinson
    "53549": "Jefferson",  # Jefferson
    "53038": "Jefferson",  # Johnson Creek
    "53551": "Jefferson",  # Lake Mills
    "53594": "Jefferson",  # Waterloo
    "53190": "Jefferson",  # Whitewater (shared area; demo mapping)
    "53094": "Jefferson",  # Watertown (shared area; demo mapping)

    # Adams County (examples)
    "53910": "Adams",  # Adams/Friendship area
    "53934": "Adams",  # Grand Marsh
    "53952": "Adams",  # Oxford
    "54457": "Adams",  # Nekoosa area (shared region; demo mapping)
}


# ----------------------------
# Global cache (fit once, reuse)
# ----------------------------
_CACHE: Dict[str, object] = {}


# ----------------------------
# Utilities
# ----------------------------
def _normalize_crop_type(crop_type: str) -> str:
    c = str(crop_type).strip().lower()
    aliases = {
        "corn": "corn",
        "corn_grain": "corn",
        "soy": "soybean",
        "soybean": "soybean",
        "soybeans": "soybean",
        "wheat": "wheat",
        "winter_wheat": "wheat",
        "spring_wheat": "wheat",
    }
    if c not in aliases:
        raise ValueError(f"Unsupported crop_type '{crop_type}'. Use Corn, Soybean, or Wheat.")
    return aliases[c]


def _parse_target_year(target_season: str) -> int:
    """
    Accepts strings like:
      'Spring 2026', '2026', 'Fall 2027'
    and returns the year integer.
    """
    s = str(target_season)
    m = re.search(r"(20\d{2})", s)
    if not m:
        raise ValueError(f"Could not parse year from target_season='{target_season}'")
    return int(m.group(1))


def _load_zip_county_map() -> Dict[str, str]:
    """
    Priority:
    1) zip_to_county_3county.csv in processed folder (if you create it)
    2) fallback DEMO_ZIP_TO_COUNTY dict
    """
    if ZIP_COUNTY_MAP_PATH.exists():
        z = pd.read_csv(ZIP_COUNTY_MAP_PATH)
        cols = {c.lower(): c for c in z.columns}
        if "zip_code" not in cols or "county" not in cols:
            raise ValueError(
                f"{ZIP_COUNTY_MAP_PATH.name} must contain columns: zip_code, county"
            )
        zip_col = cols["zip_code"]
        county_col = cols["county"]
        z[zip_col] = z[zip_col].astype(str).str.extract(r"(\d{5})", expand=False)
        z[county_col] = z[county_col].astype(str).str.strip().str.title()
        z = z.dropna(subset=[zip_col, county_col]).drop_duplicates(subset=[zip_col], keep="last")
        return dict(zip(z[zip_col], z[county_col]))

    return DEMO_ZIP_TO_COUNTY.copy()


def _resolve_county_from_zip(zip_code: str) -> str:
    z = str(zip_code).strip()
    m = re.search(r"(\d{5})", z)
    if not m:
        raise ValueError(f"zip_code '{zip_code}' is not a valid 5-digit ZIP")
    z5 = m.group(1)

    zip_map = _load_zip_county_map()
    county = zip_map.get(z5)
    if county is None:
        raise ValueError(
            f"ZIP {z5} is not mapped in the current 3-county demo map. "
            f"Add it to {ZIP_COUNTY_MAP_PATH.name} (zip_code,county) or DEMO_ZIP_TO_COUNTY."
        )
    return county


def _safe_float(x, default: Optional[float] = None) -> Optional[float]:
    try:
        if x is None:
            return default
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


# ----------------------------
# Load + fit once
# ----------------------------
def _ensure_artifacts_loaded() -> None:
    if _CACHE.get("ready"):
        return

    if not TRAIN_PANEL_PATH.exists():
        raise FileNotFoundError(f"Training panel not found: {TRAIN_PANEL_PATH}")
    if not CLIMATE_YEAR_PATH.exists():
        raise FileNotFoundError(f"Climate-year features not found: {CLIMATE_YEAR_PATH}")

    train_df = pd.read_csv(TRAIN_PANEL_PATH)
    train_df = train_df[train_df[TARGET].notna()].copy()

    climate_year_df = pd.read_csv(CLIMATE_YEAR_PATH)
    climate_year_df["county"] = climate_year_df["county"].astype(str).str.strip().str.title()

    modeling_all_df = None
    if MODELING_PANEL_ALL_PATH.exists():
        modeling_all_df = pd.read_csv(MODELING_PANEL_ALL_PATH)
        if "county" in modeling_all_df.columns:
            modeling_all_df["county"] = modeling_all_df["county"].astype(str).str.strip().str.title()
        if "crop_type" in modeling_all_df.columns:
            modeling_all_df["crop_type"] = modeling_all_df["crop_type"].astype(str).str.strip().str.lower()

    # Fit regression model + estimate sigma (same logic as starter script)
    oof_df, final_model = fit_time_split_oof(train_df)
    sigma = estimate_residual_sigma(oof_df)

    _CACHE["train_df"] = train_df
    _CACHE["climate_year_df"] = climate_year_df
    _CACHE["modeling_all_df"] = modeling_all_df
    _CACHE["model"] = final_model
    _CACHE["sigma"] = sigma
    _CACHE["ready"] = True


# ----------------------------
# Feature building for inference
# ----------------------------
def _select_reference_row(
    train_df: pd.DataFrame,
    county: str,
    crop_type: str,
    target_year: int,
) -> pd.Series:
    """
    Pick the latest available historical row for this county+crop before target_year.
    This row provides the local baseline context (mean_yield_10y_prior, std, loss ratio, etc.)
    """
    d = train_df.copy()
    d["county"] = d["county"].astype(str).str.strip().str.title()
    d["crop_type"] = d["crop_type"].astype(str).str.strip().str.lower()

    cand = d[
        (d["county"] == county)
        & (d["crop_type"] == crop_type)
        & (d["year"] < target_year)
    ].sort_values("year")

    if cand.empty:
        # fallback: latest available for county+crop at all
        cand = d[(d["county"] == county) & (d["crop_type"] == crop_type)].sort_values("year")

    if cand.empty:
        # final fallback: crop-only
        cand = d[d["crop_type"] == crop_type].sort_values("year")

    if cand.empty:
        raise ValueError(f"No historical rows found for crop={crop_type}")

    return cand.iloc[-1]


def _project_climate_features_for_target_year(
    climate_year_df: pd.DataFrame,
    county: str,
    target_year: int,
    lookback_years: int = 3,
) -> Dict[str, float]:
    """
    Since we don't have a weather forecast in this MVP, use recent historical climatology
    (rolling mean over the last N available years before target_year).
    """
    d = climate_year_df.copy()
    d["county"] = d["county"].astype(str).str.strip().str.title()
    d["year"] = pd.to_numeric(d["year"], errors="coerce")

    c = d[(d["county"] == county) & (d["year"] < target_year)].sort_values("year")
    if c.empty:
        c = d[d["county"] == county].sort_values("year")

    if c.empty:
        raise ValueError(f"No climate-year rows found for county={county}")

    # Prefer complete years if the flag exists
    if "is_complete_year_climate" in c.columns:
        cc = c[c["is_complete_year_climate"] == 1]
        if not cc.empty:
            c = cc

    recent = c.tail(lookback_years)
    if recent.empty:
        recent = c.tail(1)

    # Build projection from climate columns that are used by the ML model
    climate_feature_cols = [col for col in NUM_FEATURES if col in recent.columns]
    out: Dict[str, float] = {}

    for col in climate_feature_cols:
        # Only climate columns should come from climate table;
        # mean_yield/yield_std/historical_loss_ratio come from reference row later.
        if col in {"mean_yield_10y_prior", "yield_std_dev_10y_prior", "yield_cv_10y_prior", "historical_loss_ratio"}:
            continue
        val = pd.to_numeric(recent[col], errors="coerce").mean()
        if pd.notna(val):
            out[col] = float(val)

    return out


def _build_model_feature_row(
    train_df: pd.DataFrame,
    climate_year_df: pd.DataFrame,
    *,
    zip_code: str,
    crop_type: str,
    target_season: str,
) -> Tuple[Dict, Dict]:
    """
    Returns:
      feature_row: dict containing NUM_FEATURES + CAT_FEATURES for the model
      context:     dict with extra info for Module 1 and metadata
    """
    county = _resolve_county_from_zip(zip_code)
    crop = _normalize_crop_type(crop_type)
    target_year = _parse_target_year(target_season)

    ref = _select_reference_row(train_df, county, crop, target_year)
    climate_proj = _project_climate_features_for_target_year(climate_year_df, county, target_year, lookback_years=3)

    # Start with a full feature row from reference row where possible
    feature_row: Dict[str, object] = {}
    for col in (NUM_FEATURES + CAT_FEATURES):
        feature_row[col] = ref[col] if col in ref.index else np.nan

    # Override categoricals with requested inputs
    feature_row["county"] = county
    feature_row["crop_type"] = crop

    # Override climate features with projected target-season climatology proxy
    for k, v in climate_proj.items():
        if k in feature_row:
            feature_row[k] = v

    # Keep baseline/yield risk context from the most recent historical row
    # (These are already in the reference row and are exactly what you want for Module 1.)
    context = {
        "zip_code": str(zip_code),
        "county": county,
        "crop_type": crop,
        "target_season": str(target_season),
        "target_year": int(target_year),
        "reference_year_used": int(ref["year"]) if "year" in ref.index and pd.notna(ref["year"]) else None,
        "mean_yield_10y_prior": _safe_float(ref.get("mean_yield_10y_prior")),
        "yield_std_dev_10y_prior": _safe_float(ref.get("yield_std_dev_10y_prior")),
        "yield_cv_10y_prior": _safe_float(ref.get("yield_cv_10y_prior")),
        "historical_loss_ratio": _safe_float(ref.get("historical_loss_ratio")),
        "climate_volatility_index": _safe_float(feature_row.get("climate_volatility_index")),
    }

    # Last cleanup for model numeric features
    for col in NUM_FEATURES:
        feature_row[col] = _safe_float(feature_row.get(col), np.nan)

    return feature_row, context


# ----------------------------
# Public prediction function (what your frontend/backend should call)
# ----------------------------
def predict_from_inputs(
    *,
    zip_code: str,
    crop_type: str,
    acreage: float,
    target_season: str,
) -> Dict:
    """
    Returns the full AgriSure payload:
      local_context, risk_signal, financial_optimization
    """
    _ensure_artifacts_loaded()

    train_df: pd.DataFrame = _CACHE["train_df"]  # type: ignore[assignment]
    climate_year_df: pd.DataFrame = _CACHE["climate_year_df"]  # type: ignore[assignment]
    model = _CACHE["model"]
    sigma: float = float(_CACHE["sigma"])

    feature_row, ctx = _build_model_feature_row(
        train_df=train_df,
        climate_year_df=climate_year_df,
        zip_code=zip_code,
        crop_type=crop_type,
        target_season=target_season,
    )

    # Module 2: Risk Signal
    risk = predict_payload(model, sigma, feature_row)

    # Module 1: Local Context
    local_context = {
        "mean_yield": round(ctx["mean_yield_10y_prior"], 4) if ctx["mean_yield_10y_prior"] is not None else None,
        "yield_std_dev": round(ctx["yield_std_dev_10y_prior"], 4) if ctx["yield_std_dev_10y_prior"] is not None else None,
        "climate_volatility_index": round(ctx["climate_volatility_index"], 4) if ctx["climate_volatility_index"] is not None else None,
        "historical_loss_ratio": round(ctx["historical_loss_ratio"], 4) if ctx["historical_loss_ratio"] is not None else None,
    }

    # Module 3: Financial Optimization
    module3 = build_module3_financial_optimization(
        severe_loss_probability=risk["severe_loss_probability"],
        acreage=float(acreage),
        mean_yield=float(local_context["mean_yield"] or 0.0),
        crop_type=str(ctx["crop_type"]),
        predicted_yield_anomaly_ratio=risk["predicted_yield_anomaly_ratio"],
        historical_loss_ratio=local_context["historical_loss_ratio"],
        climate_volatility_index=local_context["climate_volatility_index"],
    )

    return {
        "local_context": local_context,
        "risk_signal": risk,
        "financial_optimization": module3,
        # Optional metadata (nice for debugging/demo transparency)
        "meta": {
            "zip_code": str(zip_code),
            "county": ctx["county"],
            "crop_type": ctx["crop_type"],
            "target_season": ctx["target_season"],
            "target_year": ctx["target_year"],
            "reference_year_used": ctx["reference_year_used"],
            "model_sigma": round(float(sigma), 4),
            "notes": [
                "Risk probability is derived from regression (yield anomaly) + residual uncertainty.",
                "Target-season climate uses recent historical climatology (rolling average proxy), not a weather forecast.",
                "ZIP->county mapping is demo-scoped to Adams/Dane/Jefferson unless you provide zip_to_county_3county.csv.",
            ],
        },
    }


# ----------------------------
# CLI for quick testing
# ----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="AgriSure MVP predictor (Module 1 + 2 + 3)")
    parser.add_argument("--zip-code", required=True, help="5-digit ZIP, e.g. 53703")
    parser.add_argument("--crop-type", required=True, help="Corn, Soybean, or Wheat")
    parser.add_argument("--acreage", required=True, type=float, help="Farm acreage")
    parser.add_argument("--target-season", required=True, help='e.g. "Spring 2026"')

    args = parser.parse_args()

    payload = predict_from_inputs(
        zip_code=args.zip_code,
        crop_type=args.crop_type,
        acreage=args.acreage,
        target_season=args.target_season,
    )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()