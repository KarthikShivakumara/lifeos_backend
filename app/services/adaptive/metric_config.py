"""
Centralized Metric Interpretation Configuration and Longitudinal Trend Evaluation.
Part of LifeOS Adaptive Intelligence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

MetricType = Literal["higher_is_better", "lower_is_better", "target_range", "neutral"]
ClinicalState = Literal["OPTIMAL", "ELEVATED", "LOW", "MONITOR"]
TrendDirection = Literal["IMPROVING", "DECLINING", "STABLE", "INSUFFICIENT_DATA"]

# Statistical change tolerance (noise filter), not a medical threshold
TREND_CHANGE_TOLERANCE = 0.03


@dataclass(frozen=True)
class MetricConfig:
    metric: str
    display_name: str
    unit: str
    metric_type: MetricType
    target_low: float | None = None
    target_high: float | None = None


METRIC_CONFIGS: dict[str, MetricConfig] = {
    # 1. Target Range Metrics (Blood Pressure, Glucose, BMI, Sleep)
    "systolic_bp": MetricConfig(
        metric="systolic_bp",
        display_name="Systolic Blood Pressure",
        unit="mmHg",
        metric_type="target_range",
        target_low=90.0,
        target_high=120.0,
    ),
    "diastolic_bp": MetricConfig(
        metric="diastolic_bp",
        display_name="Diastolic Blood Pressure",
        unit="mmHg",
        metric_type="target_range",
        target_low=60.0,
        target_high=80.0,
    ),
    "glucose": MetricConfig(
        metric="glucose",
        display_name="Blood Glucose",
        unit="mg/dL",
        metric_type="target_range",
        target_low=70.0,
        target_high=100.0,
    ),
    "bmi": MetricConfig(
        metric="bmi",
        display_name="Body Mass Index",
        unit="kg/m²",
        metric_type="target_range",
        target_low=18.5,
        target_high=24.9,
    ),
    "sleep_hours": MetricConfig(
        metric="sleep_hours",
        display_name="Sleep Duration",
        unit="hours",
        metric_type="target_range",
        target_low=7.0,
        target_high=9.0,
    ),
    # 2. Higher is Better Metrics
    "steps": MetricConfig(
        metric="steps",
        display_name="Daily Steps",
        unit="steps",
        metric_type="higher_is_better",
    ),
    "active_minutes": MetricConfig(
        metric="active_minutes",
        display_name="Active Minutes",
        unit="minutes",
        metric_type="higher_is_better",
    ),
    # 3. Lower is Better Metrics
    "sedentary_hours": MetricConfig(
        metric="sedentary_hours",
        display_name="Sedentary Duration",
        unit="hours",
        metric_type="lower_is_better",
    ),
    "sodium": MetricConfig(
        metric="sodium",
        display_name="Sodium Intake",
        unit="mg",
        metric_type="lower_is_better",
    ),
    "sugar": MetricConfig(
        metric="sugar",
        display_name="Sugar Intake",
        unit="g",
        metric_type="lower_is_better",
    ),
    # 4. Neutral / Monitor Only Metrics
    "weight": MetricConfig(
        metric="weight",
        display_name="Body Weight",
        unit="kg",
        metric_type="neutral",
    ),
    "calories": MetricConfig(
        metric="calories",
        display_name="Caloric Intake",
        unit="kcal",
        metric_type="neutral",
    ),
    "protein": MetricConfig(
        metric="protein",
        display_name="Protein Intake",
        unit="g",
        metric_type="neutral",
    ),
    "fiber": MetricConfig(
        metric="fiber",
        display_name="Fiber Intake",
        unit="g",
        metric_type="neutral",
    ),
}


def get_metric_config(metric: str) -> MetricConfig:
    """Returns metric configuration or a safe neutral default for unknown metrics."""
    return METRIC_CONFIGS.get(
        metric,
        MetricConfig(
            metric=metric,
            display_name=metric.replace("_", " ").title(),
            unit="",
            metric_type="neutral",
        ),
    )


def evaluate_clinical_state(metric: str, value: float | None) -> ClinicalState:
    """Evaluates whether the current value falls inside or outside the reference range.
    Separates clinical state (normality) from directional trend."""
    if value is None:
        return "MONITOR"

    try:
        val = float(value)
    except (ValueError, TypeError):
        return "MONITOR"

    cfg = get_metric_config(metric)
    if cfg.metric_type == "target_range" and cfg.target_low is not None and cfg.target_high is not None:
        if val < cfg.target_low:
            return "LOW"
        elif val > cfg.target_high:
            return "ELEVATED"
        else:
            return "OPTIMAL"

    return "MONITOR"


def evaluate_metric_trend(
    metric: str,
    r_7d: float | None,
    r_30d: float | None,
    tolerance: float = TREND_CHANGE_TOLERANCE,
) -> TrendDirection:
    """Evaluates longitudinal trend direction between rolling 7-day average and 30-day baseline.

    Distinguishes trend direction from clinical normality:
    - Target-range metrics (BP, glucose, BMI, sleep): evaluates movement closer to or farther from boundaries.
    - Values remaining inside normal reference range are classified as STABLE.
    - Higher-is-better metrics (steps, active minutes): increase is IMPROVING, decrease is DECLINING.
    - Lower-is-better metrics (sedentary, sodium, sugar): decrease is IMPROVING, increase is DECLINING.
    - Neutral metrics (weight, calories, protein, fiber): classified as STABLE to avoid unwarranted clinical judgments.
    """
    if r_7d is None or r_30d is None:
        return "INSUFFICIENT_DATA"

    try:
        val_7d = float(r_7d)
        val_30d = float(r_30d)
    except (ValueError, TypeError):
        return "INSUFFICIENT_DATA"

    # Handle negative / invalid numbers gracefully
    if val_7d < 0 or val_30d < 0:
        return "INSUFFICIENT_DATA"

    # Zero baseline handling
    if abs(val_30d) < 1e-6:
        if abs(val_7d) < 1e-6:
            return "STABLE"
        cfg = get_metric_config(metric)
        if cfg.metric_type == "higher_is_better":
            return "IMPROVING"
        elif cfg.metric_type == "lower_is_better":
            return "DECLINING"
        return "STABLE"

    diff = val_7d - val_30d
    rel_diff = diff / (abs(val_30d) + 1e-5)

    # Statistical change tolerance filter (noise filter)
    # Variations within tolerance (< 3%) are classified as STABLE
    if abs(rel_diff) < tolerance:
        return "STABLE"

    cfg = get_metric_config(metric)

    # 1. Target Range Evaluation
    if cfg.metric_type == "target_range" and cfg.target_low is not None and cfg.target_high is not None:
        low = cfg.target_low
        high = cfg.target_high

        # Case A: Both baseline and current are comfortably inside target range -> STABLE
        if low <= val_30d <= high and low <= val_7d <= high:
            return "STABLE"

        # Case B: Baseline was outside, current is now within target range -> IMPROVING
        if (val_30d < low or val_30d > high) and (low <= val_7d <= high):
            return "IMPROVING"

        # Case C: Baseline was inside, current has breached outside target range -> DECLINING
        if (low <= val_30d <= high) and (val_7d < low or val_7d > high):
            return "DECLINING"

        # Case D: Both outside above upper boundary (e.g. elevated BP, glucose, BMI > 24.9)
        if val_30d > high and val_7d > high:
            # Moving downward closer to upper boundary is IMPROVING
            return "IMPROVING" if val_7d < val_30d else "DECLINING"

        # Case E: Both outside below lower boundary (e.g. low BP, sleep < 7.0h, BMI < 18.5)
        if val_30d < low and val_7d < low:
            # Moving upward closer to lower boundary is IMPROVING
            return "IMPROVING" if val_7d > val_30d else "DECLINING"

        # Case F: Crossed boundary in opposite direction (e.g. 5h sleep to 11h sleep)
        dist_30 = min(abs(val_30d - low), abs(val_30d - high))
        dist_7 = min(abs(val_7d - low), abs(val_7d - high))
        if dist_7 < dist_30:
            return "IMPROVING"
        elif dist_7 > dist_30:
            return "DECLINING"
        return "STABLE"

    # Statistical tolerance check for non-target-range metrics
    if abs(rel_diff) < tolerance:
        return "STABLE"

    # 2. Higher is better
    if cfg.metric_type == "higher_is_better":
        return "IMPROVING" if rel_diff > 0 else "DECLINING"

    # 3. Lower is better
    if cfg.metric_type == "lower_is_better":
        return "DECLINING" if rel_diff > 0 else "IMPROVING"

    # 4. Neutral / Monitor only
    return "STABLE"
