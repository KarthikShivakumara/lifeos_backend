"""
Unit Tests for Longitudinal Trend Polarity and Reference-Range Awareness.
Tests Task 1A clinical correctness for LifeOS.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import pytest

from app.services.adaptive.baseline_service import calculate_metric_baseline
from app.services.adaptive.metric_config import (
    evaluate_clinical_state,
    evaluate_metric_trend,
    get_metric_config,
)


# ==============================================================================
# 1. Blood Pressure Polarity & Target Range Tests
# ==============================================================================

def test_systolic_bp_120_to_160_is_declining():
    """Rising systolic BP from normal to hypertensive must be DECLINING, never IMPROVING."""
    trend = evaluate_metric_trend("systolic_bp", r_7d=160.0, r_30d=120.0)
    assert trend == "DECLINING"


def test_systolic_bp_160_to_120_is_improving():
    """Falling systolic BP from hypertensive towards normal boundary must be IMPROVING."""
    trend = evaluate_metric_trend("systolic_bp", r_7d=120.0, r_30d=160.0)
    assert trend == "IMPROVING"


def test_systolic_bp_small_change_within_tolerance_is_stable():
    """Small BP variation within statistical tolerance (< 3%) must remain STABLE."""
    # 120 to 121 is ~0.83% change
    trend = evaluate_metric_trend("systolic_bp", r_7d=121.0, r_30d=120.0)
    assert trend == "STABLE"


def test_systolic_bp_160_to_150_improving_trend():
    """A decrease from 160 to 150 mmHg (>3% drop) moves closer to the 120 mmHg target boundary."""
    trend = evaluate_metric_trend("systolic_bp", r_7d=150.0, r_30d=160.0)
    assert trend == "IMPROVING"


def test_diastolic_bp_polarity():
    """Diastolic BP 75 -> 95 is DECLINING, 95 -> 75 is IMPROVING."""
    assert evaluate_metric_trend("diastolic_bp", r_7d=95.0, r_30d=75.0) == "DECLINING"
    assert evaluate_metric_trend("diastolic_bp", r_7d=75.0, r_30d=95.0) == "IMPROVING"
    assert evaluate_metric_trend("diastolic_bp", r_7d=76.0, r_30d=75.0) == "STABLE"


# ==============================================================================
# 2. Glucose Polarity & Target Range Tests
# ==============================================================================

def test_glucose_rising_is_declining():
    """Fasting glucose rising from 90 to 140 mg/dL must be DECLINING."""
    assert evaluate_metric_trend("glucose", r_7d=140.0, r_30d=90.0) == "DECLINING"


def test_glucose_falling_is_improving():
    """Fasting glucose falling from 140 to 100 mg/dL must be IMPROVING."""
    assert evaluate_metric_trend("glucose", r_7d=100.0, r_30d=140.0) == "IMPROVING"


def test_glucose_small_change_is_stable():
    """Glucose 90 to 92 mg/dL is within statistical tolerance and normal range."""
    assert evaluate_metric_trend("glucose", r_7d=92.0, r_30d=90.0) == "STABLE"


# ==============================================================================
# 3. BMI Target Range Tests (Range: 18.5 - 24.9)
# ==============================================================================

def test_bmi_within_target_range_is_stable():
    """Values remaining inside the normal BMI window (18.5 - 24.9) must be STABLE."""
    assert evaluate_metric_trend("bmi", r_7d=24.0, r_30d=23.0) == "STABLE"
    assert evaluate_metric_trend("bmi", r_7d=23.5, r_30d=23.0) == "STABLE"


def test_bmi_obese_decreasing_towards_target_is_improving():
    """BMI decreasing from 32 to 28 moves closer to 24.9 boundary and is IMPROVING."""
    assert evaluate_metric_trend("bmi", r_7d=28.0, r_30d=32.0) == "IMPROVING"


def test_bmi_increasing_further_into_obesity_is_declining():
    """BMI increasing from 28 to 32 moves farther from normal range and is DECLINING."""
    assert evaluate_metric_trend("bmi", r_7d=32.0, r_30d=28.0) == "DECLINING"


# ==============================================================================
# 4. Sleep Target Range Tests (Range: 7.0 - 9.0 hours)
# ==============================================================================

def test_sleep_insufficient_to_target_is_improving():
    """Sleep increasing from 5.0h to 7.5h (reaching optimal 7-9h window) is IMPROVING."""
    assert evaluate_metric_trend("sleep_hours", r_7d=7.5, r_30d=5.0) == "IMPROVING"


def test_sleep_within_target_window_is_stable():
    """Sleep moving from 7.0h to 8.0h (both inside 7-9h window) is STABLE."""
    assert evaluate_metric_trend("sleep_hours", r_7d=8.0, r_30d=7.0) == "STABLE"


def test_sleep_leaving_target_window_is_declining():
    """Sleep decreasing from 8.0h to 6.0h (falling below 7.0h boundary) is DECLINING."""
    assert evaluate_metric_trend("sleep_hours", r_7d=6.0, r_30d=8.0) == "DECLINING"


# ==============================================================================
# 5. Higher-is-Better & Lower-is-Better Metrics
# ==============================================================================

def test_steps_directionality():
    """Steps rising is IMPROVING, falling is DECLINING."""
    assert evaluate_metric_trend("steps", r_7d=8000.0, r_30d=4000.0) == "IMPROVING"
    assert evaluate_metric_trend("steps", r_7d=4000.0, r_30d=8000.0) == "DECLINING"
    assert evaluate_metric_trend("steps", r_7d=5050.0, r_30d=5000.0) == "STABLE"


def test_sedentary_and_dietary_lower_is_better():
    """Sedentary hours and sodium decreasing is IMPROVING, increasing is DECLINING."""
    assert evaluate_metric_trend("sedentary_hours", r_7d=6.0, r_30d=10.0) == "IMPROVING"
    assert evaluate_metric_trend("sedentary_hours", r_7d=10.0, r_30d=6.0) == "DECLINING"
    assert evaluate_metric_trend("sodium", r_7d=1800.0, r_30d=3000.0) == "IMPROVING"
    assert evaluate_metric_trend("sodium", r_7d=3000.0, r_30d=1800.0) == "DECLINING"


def test_neutral_metrics_are_classified_stable():
    """Weight, calories, protein, and fiber without individual clinical targets remain STABLE."""
    assert evaluate_metric_trend("weight", r_7d=75.0, r_30d=70.0) == "STABLE"
    assert evaluate_metric_trend("calories", r_7d=2500.0, r_30d=2000.0) == "STABLE"
    assert evaluate_metric_trend("protein", r_7d=90.0, r_30d=60.0) == "STABLE"
    assert evaluate_metric_trend("fiber", r_7d=25.0, r_30d=15.0) == "STABLE"


# ==============================================================================
# 6. Edge Cases & Boundary Handling
# ==============================================================================

def test_edge_cases_zero_missing_invalid():
    """System must handle zero baseline, missing, negative, and equal values safely."""
    # Zero baseline
    assert evaluate_metric_trend("steps", r_7d=0.0, r_30d=0.0) == "STABLE"
    assert evaluate_metric_trend("steps", r_7d=5000.0, r_30d=0.0) == "IMPROVING"
    assert evaluate_metric_trend("sodium", r_7d=2000.0, r_30d=0.0) == "DECLINING"

    # Missing / None
    assert evaluate_metric_trend("systolic_bp", r_7d=None, r_30d=120.0) == "INSUFFICIENT_DATA"
    assert evaluate_metric_trend("systolic_bp", r_7d=120.0, r_30d=None) == "INSUFFICIENT_DATA"

    # Invalid / Negative
    assert evaluate_metric_trend("systolic_bp", r_7d=-10.0, r_30d=120.0) == "INSUFFICIENT_DATA"
    assert evaluate_metric_trend("systolic_bp", r_7d=120.0, r_30d=-5.0) == "INSUFFICIENT_DATA"

    # Exactly Equal
    assert evaluate_metric_trend("systolic_bp", r_7d=120.0, r_30d=120.0) == "STABLE"
    assert evaluate_metric_trend("steps", r_7d=6500.0, r_30d=6500.0) == "STABLE"


def test_calculate_metric_baseline_insufficient_points():
    """Fewer than 3 time-series points must yield INSUFFICIENT_DATA."""
    now = datetime.utcnow()
    points = [
        (now - timedelta(days=2), 120.0),
        (now - timedelta(days=1), 122.0),
    ]
    res = calculate_metric_baseline(points, metric="systolic_bp")
    assert res["trend"] == "INSUFFICIENT_DATA"


def test_calculate_metric_baseline_with_metric_integration():
    """calculate_metric_baseline produces metric-aware trend when sufficient points exist."""
    now = datetime.utcnow()
    # 5 points of increasing BP from 120 to 160
    points = [
        (now - timedelta(days=20), 120.0),
        (now - timedelta(days=15), 125.0),
        (now - timedelta(days=10), 130.0),
        (now - timedelta(days=3), 155.0),
        (now - timedelta(days=1), 160.0),
    ]
    res = calculate_metric_baseline(points, metric="systolic_bp")
    # r_7d will be ~157.5, r_30d will be ~138.0; BP rose from 138 to 157.5, so it must be DECLINING
    assert res["trend"] == "DECLINING"


# ==============================================================================
# 7. Clinical State vs Trend Direction Separation
# ==============================================================================

def test_clinical_state_evaluation():
    """Evaluates reference range status independently from directional trend."""
    # Systolic BP: [90, 120]
    assert evaluate_clinical_state("systolic_bp", 115.0) == "OPTIMAL"
    assert evaluate_clinical_state("systolic_bp", 145.0) == "ELEVATED"
    assert evaluate_clinical_state("systolic_bp", 80.0) == "LOW"

    # Glucose: [70, 100]
    assert evaluate_clinical_state("glucose", 85.0) == "OPTIMAL"
    assert evaluate_clinical_state("glucose", 135.0) == "ELEVATED"
    assert evaluate_clinical_state("glucose", 55.0) == "LOW"

    # BMI: [18.5, 24.9]
    assert evaluate_clinical_state("bmi", 22.0) == "OPTIMAL"
    assert evaluate_clinical_state("bmi", 29.5) == "ELEVATED"
    assert evaluate_clinical_state("bmi", 16.5) == "LOW"

    # Neutral / Unbounded
    assert evaluate_clinical_state("weight", 70.0) == "MONITOR"
    assert evaluate_clinical_state("systolic_bp", None) == "MONITOR"
