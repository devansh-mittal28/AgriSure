from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import math


# ----------------------------
# Defaults / Tunables (MVP)
# ----------------------------

# Standard coverage levels the frontend expects
DEFAULT_COVERAGE_LEVELS = [50, 60, 70, 75, 80, 85]

# Approximate crop prices (USD per unit) for MVP demo.
# You should replace with current season assumptions or user-selected prices later.
DEFAULT_CROP_PRICES = {
    "corn": 4.75,     # $/bushel
    "soybean": 11.80, # $/bushel
    "wheat": 6.20,    # $/bushel
}

# Simplified subsidy schedule (heuristic / demo-friendly, not exact RMA by plan/unit type).
# Values are "percent of premium subsidized".
SUBSIDY_BY_COVERAGE = {
    50: 0.67,
    55: 0.64,
    60: 0.64,
    65: 0.59,
    70: 0.59,
    75: 0.55,
    80: 0.48,
    85: 0.38,
}

# Coverage load multiplier (higher coverage -> higher premium intensity)
# This makes premium increase faster than linearly with coverage.
COVERAGE_PREMIUM_LOAD = {
    50: 0.75,
    55: 0.82,
    60: 0.90,
    65: 0.98,
    70: 1.08,
    75: 1.20,
    80: 1.38,
    85: 1.60,
}


@dataclass
class CoveragePlanResult:
    coverage_level: int
    price_per_unit: float
    liability_dollars: float
    producer_premium: float
    expected_net_profit: float
    expected_insurance_value_delta: float
    severe_scenario_indemnity: float
    severe_scenario_net_profit: float
    worst_case_downside: float
    optimization_score: float


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _safe_float(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _get_crop_price(crop_type: Optional[str], price_per_unit: Optional[float]) -> float:
    if price_per_unit is not None:
        return _safe_float(price_per_unit)
    crop = (crop_type or "").strip().lower()
    return DEFAULT_CROP_PRICES.get(crop, 5.0)  # fallback


def _risk_multiplier_from_inputs(
    severe_loss_probability: float,
    historical_loss_ratio: Optional[float] = None,
    climate_volatility_index: Optional[float] = None,
) -> float:
    """
    Adjusts base premium rate modestly using available risk signals.
    Keep this bounded to avoid crazy outputs in MVP.
    """
    p = _clip(_safe_float(severe_loss_probability), 0.0, 1.0)
    hlr = _safe_float(historical_loss_ratio, default=1.0)  # ratio of indemnity/premium historically
    cvi = _safe_float(climate_volatility_index, default=0.5)  # 0..1

    # Map inputs to moderate multipliers
    # severe-loss prob effect (higher p -> higher premium)
    p_mult = 0.85 + 1.30 * p              # ~0.85 to 2.15
    # historical loss ratio effect (center around 1.0)
    hlr_mult = 0.80 + 0.35 * _clip(hlr, 0.0, 2.0)  # ~0.80 to 1.50
    # climate volatility effect
    cvi_mult = 0.90 + 0.40 * _clip(cvi, 0.0, 1.0)  # ~0.90 to 1.30

    mult = p_mult * hlr_mult * cvi_mult
    return _clip(mult, 0.70, 2.20)


def _producer_premium_dollars(
    coverage_level: int,
    mean_yield: float,
    acreage: float,
    price_per_unit: float,
    base_actuarial_rate: float,
    severe_loss_probability: float,
    historical_loss_ratio: Optional[float],
    climate_volatility_index: Optional[float],
) -> Tuple[float, float]:
    """
    Returns (producer_premium, liability).
    """
    cov = coverage_level / 100.0
    liability = max(mean_yield, 0.0) * max(acreage, 0.0) * max(price_per_unit, 0.0) * cov

    subsidy = SUBSIDY_BY_COVERAGE.get(coverage_level, 0.50)
    load = COVERAGE_PREMIUM_LOAD.get(coverage_level, 1.0)
    risk_mult = _risk_multiplier_from_inputs(
        severe_loss_probability=severe_loss_probability,
        historical_loss_ratio=historical_loss_ratio,
        climate_volatility_index=climate_volatility_index,
    )

    gross_premium = liability * base_actuarial_rate * load * risk_mult
    producer_premium = gross_premium * (1.0 - subsidy)

    return producer_premium, liability


def _yield_to_revenue(yield_per_acre: float, acreage: float, price_per_unit: float) -> float:
    return max(yield_per_acre, 0.0) * max(acreage, 0.0) * max(price_per_unit, 0.0)


def optimize_coverage(
    *,
    severe_loss_probability: float,
    acreage: float,
    mean_yield: float,
    crop_type: Optional[str] = None,
    predicted_yield_anomaly_ratio: float = 1.0,
    climate_volatility_index: Optional[float] = None,
    historical_loss_ratio: Optional[float] = None,
    price_per_unit: Optional[float] = None,
    coverage_levels: Optional[List[int]] = None,
    # Severe scenario assumptions:
    severe_yield_anomaly_ratio: float = 0.55,  # catastrophic scenario yield = 55% of baseline
    # Premium assumptions:
    base_actuarial_rate: float = 0.08,
    # Costs (optional): if omitted, expected_roi acts like gross-profit before non-insurance operating costs
    variable_cost_per_acre: float = 0.0,
    fixed_cost_total: float = 0.0,
    # Optimization preference: higher => stronger downside protection preference
    risk_aversion_lambda: float = 0.15,
    return_plan_table: bool = False,
) -> Dict:
    """
    Returns the Module 3 payload:
      recommended_coverage_level, expected_roi, worst_case_estimate

    Notes
    -----
    - expected_roi is returned as expected net profit (USD) under the recommended plan.
    - worst_case_estimate is returned as a positive dollar downside amount (USD) under severe-loss scenario,
      relative to the "normal-year projected gross revenue" benchmark, after insurance.
    - If variable_cost_per_acre/fixed_cost_total are not provided, this is still useful as a relative optimizer.
    """
    p_severe = _clip(_safe_float(severe_loss_probability), 0.0, 1.0)
    acreage = max(_safe_float(acreage), 0.0)
    mean_yield = max(_safe_float(mean_yield), 0.0)
    pred_ratio = max(_safe_float(predicted_yield_anomaly_ratio, 1.0), 0.0)
    severe_ratio = _clip(_safe_float(severe_yield_anomaly_ratio, 0.55), 0.0, 1.0)

    if coverage_levels is None:
        coverage_levels = DEFAULT_COVERAGE_LEVELS
    coverage_levels = sorted(set(int(x) for x in coverage_levels))

    px = _get_crop_price(crop_type, price_per_unit)

    # Scenario yields
    normal_yield_per_acre = mean_yield * pred_ratio
    severe_yield_per_acre = mean_yield * severe_ratio

    # Scenario revenues (without insurance)
    normal_revenue = _yield_to_revenue(normal_yield_per_acre, acreage, px)
    severe_revenue_no_ins = _yield_to_revenue(severe_yield_per_acre, acreage, px)

    operating_costs = max(_safe_float(variable_cost_per_acre), 0.0) * acreage + max(_safe_float(fixed_cost_total), 0.0)

    # Baseline (no insurance) expected net profit for comparison
    expected_net_no_ins = ((1.0 - p_severe) * normal_revenue + p_severe * severe_revenue_no_ins) - operating_costs

    plan_results: List[CoveragePlanResult] = []

    for cov_pct in coverage_levels:
        cov = cov_pct / 100.0

        producer_premium, liability = _producer_premium_dollars(
            coverage_level=cov_pct,
            mean_yield=mean_yield,
            acreage=acreage,
            price_per_unit=px,
            base_actuarial_rate=base_actuarial_rate,
            severe_loss_probability=p_severe,
            historical_loss_ratio=historical_loss_ratio,
            climate_volatility_index=climate_volatility_index,
        )

        # Revenue protection style indemnity (simplified MVP)
        guaranteed_revenue = _yield_to_revenue(mean_yield * cov, acreage, px)
        severe_actual_revenue = severe_revenue_no_ins
        severe_indemnity = max(0.0, guaranteed_revenue - severe_actual_revenue)

        # Net profit by scenario under this plan
        normal_net_profit = normal_revenue - producer_premium - operating_costs
        severe_net_profit = severe_actual_revenue + severe_indemnity - producer_premium - operating_costs

        # Expected net profit under plan
        expected_net_profit = (1.0 - p_severe) * normal_net_profit + p_severe * severe_net_profit

        # Incremental insurance value vs no insurance
        expected_delta = expected_net_profit - expected_net_no_ins

        # "Worst-case downside" (positive number) relative to projected normal revenue benchmark
        # This answers: how much money could you still be down in a severe year, even with this coverage?
        # Using net profit benchmark under normal-year projection (same costs, same plan premium).
        normal_benchmark_net = normal_net_profit
        worst_case_downside = max(0.0, normal_benchmark_net - severe_net_profit)

        # Optimization score: maximize expected profit while penalizing downside
        score = expected_net_profit - (risk_aversion_lambda * worst_case_downside)

        plan_results.append(
            CoveragePlanResult(
                coverage_level=cov_pct,
                price_per_unit=px,
                liability_dollars=liability,
                producer_premium=producer_premium,
                expected_net_profit=expected_net_profit,
                expected_insurance_value_delta=expected_delta,
                severe_scenario_indemnity=severe_indemnity,
                severe_scenario_net_profit=severe_net_profit,
                worst_case_downside=worst_case_downside,
                optimization_score=score,
            )
        )

    # Pick best plan
    # Tie-breakers:
    # 1) higher score
    # 2) higher expected profit
    # 3) lower downside
    ranked = sorted(
        plan_results,
        key=lambda r: (r.optimization_score, r.expected_net_profit, -r.worst_case_downside),
        reverse=True,
    )
    best = ranked[0]

    result = {
        "recommended_coverage_level": int(best.coverage_level),
        "expected_roi": round(float(best.expected_net_profit), 2),
        "worst_case_estimate": round(float(best.worst_case_downside), 2),
    }

    if return_plan_table:
        result["plan_table"] = [asdict(r) for r in sorted(plan_results, key=lambda x: x.coverage_level)]
        # Round numeric values for cleaner JSON/debug output
        for row in result["plan_table"]:
            for k, v in list(row.items()):
                if isinstance(v, float):
                    row[k] = round(v, 2)

    return result


def build_module3_financial_optimization(
    *,
    severe_loss_probability: float,
    acreage: float,
    mean_yield: float,
    crop_type: Optional[str] = None,
    predicted_yield_anomaly_ratio: float = 1.0,
    climate_volatility_index: Optional[float] = None,
    historical_loss_ratio: Optional[float] = None,
    price_per_unit: Optional[float] = None,
) -> Dict:
    """
    Thin wrapper that returns exactly the frontend Module 3 schema.
    """
    return optimize_coverage(
        severe_loss_probability=severe_loss_probability,
        acreage=acreage,
        mean_yield=mean_yield,
        crop_type=crop_type,
        predicted_yield_anomaly_ratio=predicted_yield_anomaly_ratio,
        climate_volatility_index=climate_volatility_index,
        historical_loss_ratio=historical_loss_ratio,
        price_per_unit=price_per_unit,
        return_plan_table=False,
    )


if __name__ == "__main__":
    # Quick smoke test using numbers similar to your example output
    demo = optimize_coverage(
        severe_loss_probability=0.0034,
        acreage=120,
        mean_yield=180,
        crop_type="corn",
        predicted_yield_anomaly_ratio=1.0307,
        historical_loss_ratio=0.22,
        climate_volatility_index=0.45,
        return_plan_table=True,
    )

    print("Module 3 output:")
    print({
        "recommended_coverage_level": demo["recommended_coverage_level"],
        "expected_roi": demo["expected_roi"],
        "worst_case_estimate": demo["worst_case_estimate"],
    })

    print("\nCoverage comparison:")
    for row in demo["plan_table"]:
        print(
            f"cov={row['coverage_level']}% | premium=${row['producer_premium']:.2f} | "
            f"exp_net=${row['expected_net_profit']:.2f} | "
            f"worst_case_downside=${row['worst_case_downside']:.2f}"
        )