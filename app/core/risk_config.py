"""
backend/app/core/risk_config.py
Centralized Configuration for LifeOS Disease Screening, Wellness Intelligence, and Risk Fusion.
All thresholds, risk bands, model names, weights, and clinical disclaimers are centralized here.
"""

from __future__ import annotations
from typing import Literal

# Risk Bands for Percentage Classification
# Low: 0% - <30%, Moderate: 30% - <60%, High: 60% - <80%, Very High: >=80%
RISK_BAND_LOW_MAX = 0.30
RISK_BAND_MODERATE_MAX = 0.60
RISK_BAND_HIGH_MAX = 0.80

RiskLevel = Literal["low", "moderate", "high", "very_high"]

def classify_risk_score(score: float) -> RiskLevel:
    """Classify risk score into project standard risk band."""
    s = float(score)
    if s < RISK_BAND_LOW_MAX:
        return "low"
    elif s < RISK_BAND_MODERATE_MAX:
        return "moderate"
    elif s < RISK_BAND_HIGH_MAX:
        return "high"
    else:
        return "very_high"

# Authoritative Operating Thresholds (tau) from Validated Model Artifacts
DISEASE_OPERATING_THRESHOLDS: dict[str, float] = {
    "heart": 0.40,
    "heart_disease": 0.40,
    "diabetes": 0.70,
    "hypertension": 0.60,
    "obesity": 0.50,
    "stroke": 0.50,
    "ckd": 0.33,
    "sleep": 0.65,
}

# Canonical Display Names for All Subsystems
DISEASE_DISPLAY_NAMES: dict[str, str] = {
    "heart": "Heart Disease",
    "heart_disease": "Heart Disease",
    "diabetes": "Type-2 Diabetes",
    "hypertension": "Hypertension",
    "obesity": "Obesity Risk",
    "stroke": "Stroke Risk",
    "ckd": "Chronic Kidney Disease",
    "sleep": "Sleep Disorder",
    "activity": "Physical Activity Calorie Expenditure",
    "nutrition": "Nutrition Engine",
}

# Production Model Architectures
DISEASE_MODEL_ARCHITECTURES: dict[str, str] = {
    "heart": "XGBoost (Sigmoid Calibrated)",
    "heart_disease": "XGBoost (Sigmoid Calibrated)",
    "diabetes": "LightGBM (Sigmoid Calibrated)",
    "hypertension": "XGBoost (Sigmoid Calibrated)",
    "obesity": "LightGBM (Sigmoid Calibrated)",
    "stroke": "LightGBM (Sigmoid Calibrated)",
    "ckd": "XGBoost (Sigmoid Calibrated)",
    "sleep": "Logistic Regression (Sigmoid Calibrated)",
    "activity": "LightGBM Continuous Regressor",
    "nutrition": "Deterministic Nutrition Engine",
}

# Default Nominal Disease Weights for Risk Fusion (Equal Weighting Strategy)
DEFAULT_DISEASE_WEIGHTS: dict[str, float] = {
    "heart": 0.25,
    "diabetes": 0.25,
    "hypertension": 0.25,
    "obesity": 0.25,
    "stroke": 0.25,
    "ckd": 0.25,
}

# High Risk Threshold triggering priority disease-specific alerts
HIGH_RISK_ALERT_THRESHOLD = 0.60

CLINICAL_DISCLAIMER = (
    "LifeOS risk scores, explanations, and priority rankings are project-level screening indicators "
    "derived from machine-learning models and clinical practice guidelines. They do NOT constitute "
    "a medical diagnosis, clinical prognosis, or treatment prescription. Always consult a qualified "
    "healthcare professional for medical evaluation."
)
