from __future__ import annotations

import json
from datetime import datetime, timedelta
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.core.deps import get_db
from app.core.security import create_access_token
from app.main import app
from app.models.report import Report
from app.models.user import User
from app.services.adaptive.report_service import (
    generate_and_persist_monthly_report,
    generate_and_persist_weekly_report,
)
from app.services.reports import (
    create_report,
    get_report_by_id,
    get_report_by_period,
    get_report_data,
    get_reports,
)


@pytest.fixture
def db_session() -> Session:
    """Provides a fresh in-memory SQLite database session with all tables created."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = session_factory()

    # Create two isolated test users
    u1 = User(
        id="user-hist-001",
        email="user1_hist@lifeos.test",
        password_hash="hash_pw_1",
        full_name="Historical User Alpha",
    )
    u2 = User(
        id="user-hist-002",
        email="user2_hist@lifeos.test",
        password_hash="hash_pw_2",
        full_name="Historical User Beta",
    )
    session.add_all([u1, u2])
    session.commit()

    yield session
    session.close()


@pytest.fixture
def client(db_session: Session) -> TestClient:
    """FastAPI TestClient with overridden get_db dependency."""
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def headers_user_a() -> dict[str, str]:
    token = create_access_token("user-hist-001")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def headers_user_b() -> dict[str, str]:
    token = create_access_token("user-hist-002")
    return {"Authorization": f"Bearer {token}"}



def test_empty_history_returns_empty_list(client: TestClient, headers_user_a: dict[str, str]):
    """Requirement J: Empty history returns an appropriate empty list."""
    response = client.get("/api/v1/reports", headers=headers_user_a)
    assert response.status_code == 200
    assert response.json() == []


def test_list_and_filter_weekly_reports(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement A & C: List and filter weekly reports for authenticated user."""
    dt1 = datetime(2026, 9, 7, 10, 0, 0)
    dt2 = datetime(2026, 9, 14, 10, 0, 0)
    dt_mo = datetime(2026, 9, 15, 10, 0, 0)

    generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt1)
    generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt2)
    generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt_mo)

    # Query with report_type=WEEKLY filter
    response = client.get("/api/v1/reports?report_type=WEEKLY", headers=headers_user_a)
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 2
    for item in items:
        assert item["report_type"] == "WEEKLY"
        assert item["user_id"] == "user-hist-001"


def test_list_and_filter_monthly_reports(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement B & C: List and filter monthly reports for authenticated user."""
    dt_mo1 = datetime(2026, 8, 15, 10, 0, 0)
    dt_mo2 = datetime(2026, 9, 15, 10, 0, 0)
    dt_wk = datetime(2026, 9, 10, 10, 0, 0)

    generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt_mo1)
    generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt_mo2)
    generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt_wk)

    # Query with report_type=MONTHLY filter
    response = client.get("/api/v1/reports?report_type=MONTHLY", headers=headers_user_a)
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 2
    for item in items:
        assert item["report_type"] == "MONTHLY"
        assert item["user_id"] == "user-hist-001"


def test_filter_by_period_key(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement D: Filter reports by specific period key."""
    dt1 = datetime(2026, 9, 7, 10, 0, 0)
    dt2 = datetime(2026, 9, 14, 10, 0, 0)

    w1 = generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt1)
    w2 = generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt2)

    r_w2 = db_session.query(Report).filter(Report.id == w2["report_id"]).first()
    p_key = r_w2.period_key

    response = client.get(f"/api/v1/reports?period_key={p_key}", headers=headers_user_a)
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 1
    assert items[0]["id"] == w2["report_id"]
    assert items[0]["period_key"] == p_key


def test_deterministic_ordering_newest_first(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement E: Reports must be returned with newest created/period first."""
    dt1 = datetime(2026, 7, 1, 10, 0, 0)
    dt2 = datetime(2026, 8, 1, 10, 0, 0)
    dt3 = datetime(2026, 9, 1, 10, 0, 0)

    r1 = generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt1)
    r2 = generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt2)
    r3 = generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt3)

    response = client.get("/api/v1/reports?report_type=MONTHLY", headers=headers_user_a)
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 3
    # Newest (dt3) must be first, oldest (dt1) must be last
    assert items[0]["id"] == r3["report_id"]
    assert items[1]["id"] == r2["report_id"]
    assert items[2]["id"] == r1["report_id"]


def test_user_a_cannot_retrieve_user_b_report_by_id(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
    headers_user_b: dict[str, str],
):
    """Requirement F: User A cannot retrieve User B's report by ID (must return 404)."""
    # Create report for User Beta
    report_b = generate_and_persist_weekly_report(
        db_session,
        "user-hist-002",
        dt=datetime(2026, 9, 14, 10, 0, 0),
    )
    r_b_id = report_b["report_id"]

    # User B can view own report
    resp_b = client.get(f"/api/v1/reports/{r_b_id}", headers=headers_user_b)
    assert resp_b.status_code == 200
    assert resp_b.json()["id"] == r_b_id

    # User A attempting to view User B's report must get 404 (preventing info leakage)
    resp_a = client.get(f"/api/v1/reports/{r_b_id}", headers=headers_user_a)
    assert resp_a.status_code == 404
    assert "not found" in resp_a.json()["detail"].lower()

    # User A attempting to view User B's structured data payload must also get 404
    resp_a_data = client.get(f"/api/v1/reports/{r_b_id}/data", headers=headers_user_a)
    assert resp_a_data.status_code == 404


def test_user_a_cannot_retrieve_user_b_report_through_filtering(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
    headers_user_b: dict[str, str],
):
    """Requirement G: User A filtering by period/type never sees User B's reports."""
    dt_shared = datetime(2026, 9, 14, 10, 0, 0)
    rep_a = generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt_shared)
    rep_b = generate_and_persist_weekly_report(db_session, "user-hist-002", dt=dt_shared)

    r_a_db = db_session.query(Report).filter(Report.id == rep_a["report_id"]).first()
    p_key = r_a_db.period_key

    # User A lists reports for that period
    resp_a = client.get(f"/api/v1/reports?period_key={p_key}", headers=headers_user_a)
    assert resp_a.status_code == 200
    items_a = resp_a.json()
    assert len(items_a) == 1
    assert items_a[0]["id"] == rep_a["report_id"]
    assert items_a[0]["user_id"] == "user-hist-001"

    # User B lists reports for that period
    resp_b = client.get(f"/api/v1/reports?period_key={p_key}", headers=headers_user_b)
    assert resp_b.status_code == 200
    items_b = resp_b.json()
    assert len(items_b) == 1
    assert items_b[0]["id"] == rep_b["report_id"]
    assert items_b[0]["user_id"] == "user-hist-002"


def test_historical_retrieval_does_not_regenerate_reports(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement H: Historical retrieval reads persisted row directly and does NOT call generation functions."""
    dt = datetime(2026, 9, 14, 10, 0, 0)
    rep = generate_and_persist_weekly_report(db_session, "user-hist-001", dt=dt)
    r_id = rep["report_id"]

    with patch("app.services.adaptive.report_service.calculate_and_update_baselines") as mock_calc, \
         patch("app.services.adaptive.report_service.evaluate_longitudinal_trends") as mock_trends:

        # Call list reports
        resp_list = client.get("/api/v1/reports?report_type=WEEKLY", headers=headers_user_a)
        assert resp_list.status_code == 200
        assert len(resp_list.json()) == 1

        # Call get report by id
        resp_single = client.get(f"/api/v1/reports/{r_id}", headers=headers_user_a)
        assert resp_single.status_code == 200

        # Call get report payload
        resp_data = client.get(f"/api/v1/reports/{r_id}/data", headers=headers_user_a)
        assert resp_data.status_code == 200

        # Verify neither calculation nor trend evaluation was called
        mock_calc.assert_not_called()
        mock_trends.assert_not_called()


def test_persisted_json_roundtrip_preserved_through_retrieval_api(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement I: Structured data_json is completely preserved and decoded accurately."""
    dt = datetime(2026, 9, 15, 10, 0, 0)
    rep = generate_and_persist_monthly_report(db_session, "user-hist-001", dt=dt)
    r_id = rep["report_id"]

    # 1. Retrieve through ReportRead endpoint
    resp_report = client.get(f"/api/v1/reports/{r_id}", headers=headers_user_a)
    assert resp_report.status_code == 200
    report_json = resp_report.json()
    assert report_json["data_json"] is not None
    decoded = json.loads(report_json["data_json"])
    assert decoded["algorithm_version"] == "1.0.0"
    assert decoded["month_name"] == "September 2026"
    assert "clinical_changes" in decoded
    assert "wellness_changes" in decoded

    # 2. Retrieve through structured data endpoint
    resp_data = client.get(f"/api/v1/reports/{r_id}/data", headers=headers_user_a)
    assert resp_data.status_code == 200
    data_payload = resp_data.json()
    assert data_payload["report_id"] == r_id
    assert data_payload["algorithm_version"] == "1.0.0"
    assert data_payload["month_name"] == "September 2026"


def test_existing_generic_report_api_backward_compatibility(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement K: Existing generic/clinical report creation and listing remains 100% compatible."""
    # Create generic report via POST /api/v1/reports
    create_payload = {
        "report_type": "CLINICAL_SUMMARY",
        "title": "Comprehensive Clinical Review",
        "summary": "Patient demonstrates optimal biometric stability.",
        "summary_text": "Patient demonstrates optimal biometric stability.",
    }
    create_resp = client.post("/api/v1/reports", json=create_payload, headers=headers_user_a)
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["title"] == "Comprehensive Clinical Review"
    assert created["report_type"] == "CLINICAL_SUMMARY"
    assert created["user_id"] == "user-hist-001"

    # List reports - generic report must be included
    list_resp = client.get("/api/v1/reports", headers=headers_user_a)
    assert list_resp.status_code == 200
    all_reports = list_resp.json()
    assert any(r["id"] == created["id"] for r in all_reports)

    # Filter by report_type=CLINICAL_SUMMARY
    filtered_resp = client.get("/api/v1/reports?report_type=CLINICAL_SUMMARY", headers=headers_user_a)
    assert filtered_resp.status_code == 200
    filtered = filtered_resp.json()
    assert len(filtered) == 1
    assert filtered[0]["id"] == created["id"]


def test_malformed_json_error_handling(
    db_session: Session,
    client: TestClient,
    headers_user_a: dict[str, str],
):
    """Requirement 11: Malformed stored JSON produces safe error handling rather than silent failure."""
    bad_report = Report(
        id="rep-bad-json",
        user_id="user-hist-001",
        report_type="WEEKLY",
        title="Corrupt Report",
        summary="Bad JSON summary",
        summary_text="Bad JSON summary",
        data_json="{invalid_json: 123",
        created_at=datetime.utcnow(),
    )
    db_session.add(bad_report)
    db_session.commit()

    # Reading the report metadata still succeeds
    resp_read = client.get("/api/v1/reports/rep-bad-json", headers=headers_user_a)
    assert resp_read.status_code == 200
    assert resp_read.json()["id"] == "rep-bad-json"

    # Reading the decoded payload returns 500 with descriptive error
    resp_data = client.get("/api/v1/reports/rep-bad-json/data", headers=headers_user_a)
    assert resp_data.status_code == 500
    assert "failed to decode" in resp_data.json()["detail"].lower()
