from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.history_service import history_service
from app.db.base import Base
from app.db.session import engine


client = TestClient(app)


def setup_function() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    history_service.clear_history()


def _get_auth_headers(email: str = "history_user@lifeos.ai", name: str = "History User") -> dict[str, str]:
    client.post("/api/v1/auth/register", json={"full_name": name, "email": email, "password": "Password123!"})
    res = client.post("/api/v1/auth/login", json={"email": email, "password": "Password123!"})
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_unauthenticated_history_requests_rejected() -> None:
    # Verify all history endpoints return 401 when called without Authorization header
    assert client.post("/api/v1/history", json={"id": "anon-01"}).status_code == 401
    assert client.get("/api/v1/history").status_code == 401
    assert client.get("/api/v1/history/trends").status_code == 401
    assert client.post("/api/v1/history/trends", json=[]).status_code == 401
    assert client.get("/api/v1/history/snap-test-01").status_code == 401
    assert client.delete("/api/v1/history/snap-test-01").status_code == 401
    assert client.delete("/api/v1/history").status_code == 401


def test_create_and_get_snapshot() -> None:
    headers = _get_auth_headers()
    payload = {
        "id": "snap-test-01",
        "timestamp": "2026-08-20T10:00:00Z",
        "assessment_input": {"systolic_bp": 120, "diastolic_bp": 80},
        "disease_results": {"heart": {"risk_score": 0.20}},
        "risk_fusion": {"overall_risk_score": 0.20, "overall_health_score": 80, "overall_risk_level": "low"},
        "recommendations": [],
    }

    response = client.post("/api/v1/history", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["id"] == "snap-test-01"

    get_resp = client.get("/api/v1/history/snap-test-01", headers=headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == "snap-test-01"


def test_history_list_ordering_and_deletion() -> None:
    headers = _get_auth_headers()

    # Create older snapshot
    client.post(
        "/api/v1/history",
        json={
            "id": "snap-old",
            "timestamp": "2026-08-10T10:00:00Z",
            "assessment_input": {"systolic_bp": 150},
            "risk_fusion": {"overall_risk_score": 0.70},
        },
        headers=headers,
    )

    # Create newer snapshot
    client.post(
        "/api/v1/history",
        json={
            "id": "snap-new",
            "timestamp": "2026-08-20T10:00:00Z",
            "assessment_input": {"systolic_bp": 130},
            "risk_fusion": {"overall_risk_score": 0.50},
        },
        headers=headers,
    )

    list_resp = client.get("/api/v1/history", headers=headers)
    assert list_resp.status_code == 200
    snaps = list_resp.json()["snapshots"]
    assert len(snaps) == 2
    assert snaps[0]["id"] == "snap-new"  # Newest first

    # Delete single snapshot
    del_resp = client.delete("/api/v1/history/snap-old", headers=headers)
    assert del_resp.status_code == 200

    list_after = client.get("/api/v1/history", headers=headers).json()
    assert len(list_after["snapshots"]) == 1
    assert list_after["snapshots"][0]["id"] == "snap-new"


def test_multi_user_history_isolation() -> None:
    headers_a = _get_auth_headers(email="usera_hist@lifeos.ai", name="User A")
    headers_b = _get_auth_headers(email="userb_hist@lifeos.ai", name="User B")

    # User A creates snapshot
    res_a = client.post(
        "/api/v1/history",
        json={
            "id": "snap-user-a-01",
            "timestamp": "2026-08-20T10:00:00Z",
            "assessment_input": {"systolic_bp": 160},
            "risk_fusion": {"overall_risk_score": 0.85},
        },
        headers=headers_a,
    )
    assert res_a.status_code == 200

    # User B list history -> 0 snapshots
    list_b = client.get("/api/v1/history", headers=headers_b).json()
    assert len(list_b["snapshots"]) == 0

    # User B cannot retrieve User A snapshot by ID -> 404
    get_b_cross = client.get("/api/v1/history/snap-user-a-01", headers=headers_b)
    assert get_b_cross.status_code == 404

    # User B cannot delete User A snapshot -> 404
    del_b_cross = client.delete("/api/v1/history/snap-user-a-01", headers=headers_b)
    assert del_b_cross.status_code == 404

    # User A's snapshot remains intact
    get_a = client.get("/api/v1/history/snap-user-a-01", headers=headers_a)
    assert get_a.status_code == 200
    assert get_a.json()["id"] == "snap-user-a-01"


def test_trend_calculation_increasing_decreasing_stable() -> None:
    headers = _get_auth_headers()

    # Snap 1
    client.post(
        "/api/v1/history",
        json={
            "id": "snap-1",
            "timestamp": "2026-08-01T10:00:00Z",
            "assessment_input": {"systolic_bp": 150, "glucose": 140},
            "disease_results": {"heart": {"risk_score": 0.60}},
            "risk_fusion": {"overall_risk_score": 0.70, "overall_health_score": 30},
        },
        headers=headers,
    )

    # Snap 2 (Significant improvement)
    client.post(
        "/api/v1/history",
        json={
            "id": "snap-2",
            "timestamp": "2026-08-15T10:00:00Z",
            "assessment_input": {"systolic_bp": 130, "glucose": 105},
            "disease_results": {"heart": {"risk_score": 0.35}},
            "risk_fusion": {"overall_risk_score": 0.40, "overall_health_score": 60},
        },
        headers=headers,
    )

    trend_resp = client.get("/api/v1/history/trends", headers=headers)
    assert trend_resp.status_code == 200, trend_resp.text
    t_data = trend_resp.json()

    assert t_data["total_snapshots_evaluated"] == 2
    ov_trend = t_data["risk_trends"]["overall"]
    assert ov_trend["direction"] == "decreasing"  # 0.70 -> 0.40
    assert ov_trend["absolute_change"] == -0.30

    heart_trend = t_data["risk_trends"]["heart"]
    assert heart_trend["direction"] == "decreasing"  # 0.60 -> 0.35

    # Check biomarker trends
    sbp_trend = next(b for b in t_data["biomarker_trends"] if b["metric"] == "systolic_bp")
    assert sbp_trend["direction"] == "decreasing"  # 150 -> 130


def test_trend_stability_tolerance() -> None:
    headers = _get_auth_headers()

    # Change of 0.01 is below tolerance 0.03 => stable
    client.post(
        "/api/v1/history",
        json={
            "id": "s1",
            "timestamp": "2026-08-01T10:00:00Z",
            "risk_fusion": {"overall_risk_score": 0.50},
        },
        headers=headers,
    )
    client.post(
        "/api/v1/history",
        json={
            "id": "s2",
            "timestamp": "2026-08-02T10:00:00Z",
            "risk_fusion": {"overall_risk_score": 0.51},  # Change = +0.01
        },
        headers=headers,
    )

    t_data = client.get("/api/v1/history/trends", headers=headers).json()
    assert t_data["risk_trends"]["overall"]["direction"] == "stable"


def test_clear_all_history() -> None:
    headers = _get_auth_headers()

    client.post("/api/v1/history", json={"id": "s1", "timestamp": "2026-08-01T10:00:00Z"}, headers=headers)
    client.post("/api/v1/history", json={"id": "s2", "timestamp": "2026-08-02T10:00:00Z"}, headers=headers)

    clr_resp = client.delete("/api/v1/history", headers=headers)
    assert clr_resp.status_code == 200
    assert clr_resp.json()["cleared_count"] == 2

    assert len(client.get("/api/v1/history", headers=headers).json()["snapshots"]) == 0


def test_health_snapshot_model_not_null_integrity() -> None:
    from sqlalchemy.exc import IntegrityError
    from app.db.session import SessionLocal
    from app.models.health_snapshot import HealthSnapshotModel

    db = SessionLocal()
    try:
        # Attempt to insert a HealthSnapshotModel without user_id
        orphan_snapshot = HealthSnapshotModel(
            id="orphan-snap-01",
            user_id=None,  # type: ignore
            timestamp="2026-08-20T10:00:00Z",
            assessment_input_json="{}",
            disease_results_json="{}",
        )
        db.add(orphan_snapshot)
        with pytest.raises(IntegrityError):
            db.commit()
    finally:
        db.rollback()
        db.close()


def test_health_snapshot_user_cascade_deletion() -> None:
    from app.db.session import SessionLocal
    from app.models.user import User
    from app.models.health_snapshot import HealthSnapshotModel

    headers_a = _get_auth_headers(email="cascade_user@lifeos.ai", name="Cascade User")
    # Create snapshot via API
    res = client.post(
        "/api/v1/history",
        json={"id": "snap-cascade-01", "timestamp": "2026-08-20T10:00:00Z", "assessment_input": {}},
        headers=headers_a,
    )
    assert res.status_code == 200

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == "cascade_user@lifeos.ai").first()
        assert user is not None
        user_id = user.id

        # Verify snapshot exists in database
        snap = db.query(HealthSnapshotModel).filter(HealthSnapshotModel.id == "snap-cascade-01").first()
        assert snap is not None
        assert snap.user_id == user_id

        # Delete user
        db.delete(user)
        db.commit()

        # Verify cascade deletion of health snapshot
        snap_after = db.query(HealthSnapshotModel).filter(HealthSnapshotModel.id == "snap-cascade-01").first()
        assert snap_after is None
    finally:
        db.close()


def test_multi_user_independent_snapshots_in_db() -> None:
    from app.db.session import SessionLocal
    from app.models.health_snapshot import HealthSnapshotModel
    from app.models.user import User

    headers_a = _get_auth_headers(email="indep_a@lifeos.ai", name="Indep User A")
    headers_b = _get_auth_headers(email="indep_b@lifeos.ai", name="Indep User B")

    client.post("/api/v1/history", json={"id": "snap-indep-a1", "timestamp": "2026-08-01T10:00:00Z"}, headers=headers_a)
    client.post("/api/v1/history", json={"id": "snap-indep-b1", "timestamp": "2026-08-01T10:00:00Z"}, headers=headers_b)

    db = SessionLocal()
    try:
        user_a = db.query(User).filter(User.email == "indep_a@lifeos.ai").first()
        user_b = db.query(User).filter(User.email == "indep_b@lifeos.ai").first()
        assert user_a is not None and user_b is not None

        snaps_a = db.query(HealthSnapshotModel).filter(HealthSnapshotModel.user_id == user_a.id).all()
        snaps_b = db.query(HealthSnapshotModel).filter(HealthSnapshotModel.user_id == user_b.id).all()

        assert len(snaps_a) == 1
        assert snaps_a[0].id == "snap-indep-a1"
        assert len(snaps_b) == 1
        assert snaps_b[0].id == "snap-indep-b1"
    finally:
        db.close()


