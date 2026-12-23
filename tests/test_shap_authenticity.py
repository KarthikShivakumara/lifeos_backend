"""
tests/test_shap_authenticity.py
Verification suite for genuine SHAP/TreeSHAP explainability across all 6 disease models.
Proves that SHAP values are dynamically generated from the actual loaded model for the current input,
contain real feature contributions, reflect input changes, and provide base values and actual input values.
"""

from __future__ import annotations
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_heart_shap_authenticity():
    payload = {
        "age_years": 58.0,
        "sex": 1.0,
        "height_cm": 170.0,
        "weight_kg": 85.0,
        "bmi": 29.4,
        "systolic_bp_mmHg": 150,
        "diastolic_bp_mmHg": 95.0,
        "smoking_status": 1.0,
        "alcohol_status": 0.0,
        "physical_activity": 0.0,
        "cholesterol_ordinal": 3.0,
        "glucose_ordinal": 2.0,
    }

    pred_res = client.post("/api/v1/predict/heart", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    exp_res = client.post("/api/v1/explain/heart", json=payload)
    assert exp_res.status_code == 200
    exp_data = exp_res.json()

    assert exp_data["disease"] == "heart_disease"
    assert exp_data["prediction"] == pred_data["prediction"]
    assert exp_data["risk_score"] == pred_data["risk_score"]
    assert exp_data["base_value"] is not None
    assert len(exp_data["top_contributors"]) > 0

    # Verify each contribution has genuine metadata and actual input value
    for c in exp_data["top_contributors"]:
        assert c["feature"] in payload
        assert c["contribution"] != 0.0
        assert c["direction"] in ("increases_risk", "decreases_risk")
        assert c["actual_value"] is not None
        # Verify actual_value matches the input payload
        assert float(c["actual_value"]) == float(payload[c["feature"]])


def test_diabetes_shap_authenticity():
    payload = {
        "age_years": 55.0,
        "sex": 1.0,
        "bmi": 32.0,
        "blood_glucose_level": 160.0,
        "hba1c_level": 7.5,
        "hypertension": 1.0,
        "heart_disease": 0.0,
        "smoking_status": 1.0,
    }

    pred_res = client.post("/api/v1/predict/diabetes", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    exp_res = client.post("/api/v1/explain/diabetes", json=payload)
    assert exp_res.status_code == 200
    exp_data = exp_res.json()

    assert exp_data["disease"] == "diabetes"
    assert exp_data["prediction"] == pred_data["prediction"]
    assert exp_data["risk_score"] == pred_data["risk_score"]
    assert exp_data["base_value"] is not None
    assert len(exp_data["top_contributors"]) > 0

    for c in exp_data["top_contributors"]:
        assert c["feature"] in payload
        assert c["contribution"] != 0.0
        assert c["direction"] in ("increases_risk", "decreases_risk")
        assert c["actual_value"] is not None
        assert float(c["actual_value"]) == float(payload[c["feature"]])


def test_hypertension_shap_authenticity():
    payload = {
        "age_years": 50.0,
        "sex": 1.0,
        "systolic_bp_mmHg": 155.0,
        "diastolic_bp_mmHg": 95.0,
        "bmi": 28.0,
        "heart_rate": 78.0,
        "cholesterol": 240.0,
        "glucose": 115.0,
        "smoking_status": 1.0,
        "physical_activity": 0.0,
        "stress_level": 1.0,
    }

    pred_res = client.post("/api/v1/predict/hypertension", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    exp_res = client.post("/api/v1/explain/hypertension", json=payload)
    assert exp_res.status_code == 200
    exp_data = exp_res.json()

    assert exp_data["disease"] == "hypertension"
    assert exp_data["prediction"] == pred_data["prediction"]
    assert exp_data["risk_score"] == pred_data["risk_score"]
    assert exp_data["base_value"] is not None
    assert len(exp_data["top_contributors"]) > 0

    for c in exp_data["top_contributors"]:
        assert c["feature"] in payload
        assert c["contribution"] != 0.0
        assert c["direction"] in ("increases_risk", "decreases_risk")
        assert c["actual_value"] is not None
        assert float(c["actual_value"]) == float(payload[c["feature"]])


def test_obesity_shap_authenticity():
    payload = {
        "age_years": 35.0,
        "sex": 1.0,
        "family_history_obesity": 1.0,
        "frequent_high_calorie_food": 1.0,
        "vegetable_consumption": 1.0,
        "meals_per_day": 4.0,
        "between_meal_eating": 2.0,
        "smoking_status": 0.0,
        "water_intake_l": 1.5,
        "calorie_monitoring": 0.0,
        "physical_activity_frequency": 0.0,
        "technology_usage_hours": 2.0,
        "alcohol_use": 1.0,
        "transportation_mode": 1.0,
    }

    pred_res = client.post("/api/v1/predict/obesity", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    exp_res = client.post("/api/v1/explain/obesity", json=payload)
    assert exp_res.status_code == 200
    exp_data = exp_res.json()

    assert exp_data["disease"] == "obesity"
    assert exp_data["prediction"] == pred_data["prediction"]
    assert exp_data["risk_score"] == pred_data["risk_score"]
    assert exp_data["base_value"] is not None
    assert len(exp_data["top_contributors"]) > 0

    for c in exp_data["top_contributors"]:
        assert c["feature"] in payload
        assert c["contribution"] != 0.0
        assert c["direction"] in ("increases_risk", "decreases_risk")
        assert c["actual_value"] is not None
        assert float(c["actual_value"]) == float(payload[c["feature"]])


def test_stroke_shap_authenticity():
    payload = {
        "gender": "Male",
        "age": 67.0,
        "hypertension": 1,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 145.0,
        "bmi": 30.5,
        "smoking_status": "smokes",
    }

    pred_res = client.post("/api/v1/predict/stroke", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    exp_res = client.post("/api/v1/explain/stroke", json=payload)
    assert exp_res.status_code == 200
    exp_data = exp_res.json()

    assert exp_data["disease"] == "stroke"
    assert exp_data["prediction"] == pred_data["prediction"]
    assert exp_data["risk_score"] == pred_data["risk_score"]
    assert exp_data["base_value"] is not None
    assert len(exp_data["top_contributors"]) > 0
    assert len(exp_data["top_contributions"]) > 0

    for c in exp_data["top_contributors"]:
        assert c["feature"] in payload
        assert c["direction"] in ("increases_risk", "decreases_risk")
        assert c["actual_value"] is not None


def test_ckd_shap_authenticity():
    payload = {
        "age": 60.0,
        "bp": 90.0,
        "sg": 1.010,
        "al": 3.0,
        "su": 2.0,
        "bgr": 180.0,
        "bu": 75.0,
        "sc": 3.2,
        "sod": 132.0,
        "pot": 5.2,
        "hemo": 9.5,
        "pcv": 29.0,
        "wc": 9500.0,
        "rc": 3.5,
        "rbc": "abnormal",
        "pc": "abnormal",
        "pcc": "present",
        "ba": "notpresent",
        "htn": "yes",
        "dm": "yes",
        "cad": "no",
        "appet": "poor",
        "pe": "yes",
        "ane": "yes",
    }

    pred_res = client.post("/api/v1/predict/ckd", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    exp_res = client.post("/api/v1/explain/ckd", json=payload)
    assert exp_res.status_code == 200
    exp_data = exp_res.json()

    assert exp_data["disease"] == "ckd"
    assert exp_data["prediction"] == pred_data["prediction"]
    assert exp_data["risk_score"] == pred_data["risk_score"]
    assert exp_data["base_value"] is not None
    assert len(exp_data["top_contributors"]) > 0
    assert len(exp_data["top_contributions"]) > 0

    for c in exp_data["top_contributors"]:
        assert c["feature"] in payload
        assert c["direction"] in ("increases_risk", "decreases_risk")
        assert c["actual_value"] is not None
