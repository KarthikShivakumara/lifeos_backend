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
from app.core.deps import get_current_user, get_db
from app.main import app
from app.models.notification import Notification
from app.models.report import Report
from app.models.user import User
from app.models.adaptive import HealthEvent, UserBaseline
from app.schemas.adaptive import WeeklyHealthReportResponse
from app.services.adaptive.report_service import (
    generate_and_persist_weekly_report,
    generate_weekly_report,
    get_or_create_weekly_report,
    get_persisted_weekly_report,
    get_weekly_period,
)
from app.core.security import create_access_token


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

    # Create two test users
    u1 = User(
        id="user-wk-001",
        email="user1_wk@lifeos.test",
        password_hash="hash_pw_1",
        full_name="Weekly User Alpha",
    )
    u2 = User(
        id="user-wk-002",
        email="user2_wk@lifeos.test",
        password_hash="hash_pw_2",
        full_name="Weekly User Beta",
    )
    session.add_all([u1, u2])
    session.commit()

    yield session
    session.close()


@pytest.fixture
def client(db_session: Session) -> TestClient:
    """FastAPI TestClient with overridden dependencies."""
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    def override_get_current_user():
        return db_session.query(User).filter(User.id == "user-wk-001").first()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_get_current_user
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


# =============================================================================
# TEST A: First weekly request creates exactly one Report row
# =============================================================================
def test_first_weekly_request_creates_single_report_row(db_session: Session):
    user_id = "user-wk-001"
    initial_reports = db_session.query(Report).filter(Report.user_id == user_id).all()
    assert len(initial_reports) == 0

    report = generate_weekly_report(db_session, user_id)
    assert report is not None
    assert report["user_id"] == user_id
    assert report["report_id"].startswith("wk-")

    stored_reports = db_session.query(Report).filter(Report.user_id == user_id).all()
    assert len(stored_reports) == 1
    stored = stored_reports[0]
    assert stored.id == report["report_id"]
    assert stored.report_type == "WEEKLY"
    assert stored.period_key is not None
    assert stored.period_start == report["period_start"]
    assert stored.period_end == report["period_end"]
    assert stored.data_json is not None


# =============================================================================
# TEST B: Second request for same user + period returns same snapshot,
# no new row, no duplicate notification, no unnecessary regeneration
# =============================================================================
def test_second_request_same_user_period_idempotency(db_session: Session):
    user_id = "user-wk-001"
    fixed_time = datetime(2026, 9, 21, 10, 0, 0)

    # First request
    r1 = generate_weekly_report(db_session, user_id, dt=fixed_time)
    r1_id = r1["report_id"]

    reports_count_1 = db_session.query(Report).filter(Report.user_id == user_id).count()
    notifs_count_1 = db_session.query(Notification).filter(Notification.user_id == user_id).count()
    assert reports_count_1 == 1
    assert notifs_count_1 == 1

    # Second request in same period
    r2 = generate_weekly_report(db_session, user_id, dt=fixed_time)
    r2_id = r2["report_id"]

    reports_count_2 = db_session.query(Report).filter(Report.user_id == user_id).count()
    notifs_count_2 = db_session.query(Notification).filter(Notification.user_id == user_id).count()

    # Assertions
    assert r2_id == r1_id, "Second request must return the exact same report ID"
    assert reports_count_2 == 1, "Second request must NOT create a new row in reports table"
    assert notifs_count_2 == 1, "Second request must NOT create duplicate notification"
    assert r1["clinical_screening_summary"] == r2["clinical_screening_summary"]
    assert r1["wellness_summary"] == r2["wellness_summary"]


# =============================================================================
# TEST C: Multi-user isolation — two users can have separate reports for same period
# =============================================================================
def test_multi_user_isolation_same_period(db_session: Session):
    user_a = "user-wk-001"
    user_b = "user-wk-002"
    fixed_time = datetime(2026, 9, 21, 12, 0, 0)

    # User A generates report
    r_a = generate_weekly_report(db_session, user_a, dt=fixed_time)

    # User B generates report for the same calendar period
    r_b = generate_weekly_report(db_session, user_b, dt=fixed_time)

    assert r_a["report_id"] != r_b["report_id"]
    assert r_a["user_id"] == user_a
    assert r_b["user_id"] == user_b

    # Verify both reports coexist in the database with the same period_key
    all_weekly = db_session.query(Report).filter(Report.report_type == "WEEKLY").all()
    assert len(all_weekly) == 2

    # Verify lookups are strictly user-scoped
    period_key, _, _ = get_weekly_period(fixed_time)
    persisted_a = get_persisted_weekly_report(db_session, user_a, period_key)
    persisted_b = get_persisted_weekly_report(db_session, user_b, period_key)

    assert persisted_a is not None
    assert persisted_b is not None
    assert persisted_a["report_id"] == r_a["report_id"]
    assert persisted_b["report_id"] == r_b["report_id"]
    assert persisted_a["user_id"] == user_a
    assert persisted_b["user_id"] == user_b


# =============================================================================
# TEST D: Persisted JSON round-trip preserves all structural fields
# =============================================================================
def test_json_roundtrip_preserves_all_fields(db_session: Session):
    user_id = "user-wk-001"
    fixed_time = datetime(2026, 9, 21, 14, 0, 0)

    original = generate_weekly_report(db_session, user_id, dt=fixed_time)
    period_key, _, _ = get_weekly_period(fixed_time)

    row = (
        db_session.query(Report)
        .filter(Report.user_id == user_id, Report.report_type == "WEEKLY", Report.period_key == period_key)
        .first()
    )
    assert row is not None
    raw_json = json.loads(row.data_json)

    # Verify all required structural elements
    assert "clinical_screening_summary" in raw_json
    assert "wellness_summary" in raw_json
    assert "sleep_trend" in raw_json
    assert "activity_trend" in raw_json
    assert "stress_trend" in raw_json
    assert "stress_summary" in raw_json
    assert "nutrition_summary" in raw_json
    assert "improvements" in raw_json
    assert "declines" in raw_json
    assert "personalized_recommendations" in raw_json
    assert "disclaimer" in raw_json
    assert "generated_at" in raw_json
    assert raw_json["algorithm_version"] == "1.0.0"

    # Verify retrieval round-trip
    restored = get_persisted_weekly_report(db_session, user_id, period_key)
    assert restored["report_id"] == original["report_id"]
    assert restored["improvements"] == original["improvements"]
    assert restored["declines"] == original["declines"]
    assert restored["wellness_summary"] == original["wellness_summary"]
    assert restored["algorithm_version"] == "1.0.0"


# =============================================================================
# TEST E: Existing WeeklyHealthReportResponse API schema remains valid
# =============================================================================
def test_weekly_report_api_endpoint_and_schema_validation(client: TestClient, db_session: Session):
    user_id = "user-wk-001"
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    # 1. First HTTP call
    res1 = client.get("/api/v1/adaptive/reports/weekly", headers=headers)
    assert res1.status_code == 200
    data1 = res1.json()

    # Validate against Pydantic schema model
    validated1 = WeeklyHealthReportResponse(**data1)
    assert validated1.report_id == data1["report_id"]
    assert validated1.user_id == user_id
    assert validated1.period_start is not None
    assert validated1.period_end is not None
    assert len(validated1.disclaimer) > 0

    # 2. Second HTTP call (should return same persisted report ID)
    res2 = client.get("/api/v1/adaptive/reports/weekly", headers=headers)
    assert res2.status_code == 200
    data2 = res2.json()
    validated2 = WeeklyHealthReportResponse(**data2)

    assert validated2.report_id == validated1.report_id
    assert data2["report_id"] == data1["report_id"]

    # Verify reports table has exactly 1 row
    reports = db_session.query(Report).filter(Report.user_id == user_id).all()
    assert len(reports) == 1


# =============================================================================
# TEST F: Historical immutability — subsequent data does not alter persisted snapshot
# =============================================================================
def test_historical_immutability_post_persistence(db_session: Session):
    user_id = "user-wk-001"
    fixed_time = datetime(2026, 9, 14, 9, 0, 0)
    period_key, _, _ = get_weekly_period(fixed_time)

    # 1. Generate baseline report
    report_orig = generate_weekly_report(db_session, user_id, dt=fixed_time)
    orig_sleep_avg = report_orig["wellness_summary"]["sleep_7d_avg_hours"]

    # 2. Later, user logs extreme new health events (e.g. 10 hours sleep, high steps)
    evt = HealthEvent(
        id="evt-new-001",
        user_id=user_id,
        event_type="SLEEP_RECORDED",
        payload={"hours": 11.5, "quality": "excellent"},
        timestamp=fixed_time + timedelta(days=2),
    )
    db_session.add(evt)
    db_session.commit()

    # 3. Retrieve report for the original period
    report_after = get_or_create_weekly_report(db_session, user_id, dt=fixed_time)

    # Snapshot MUST NOT change
    assert report_after["report_id"] == report_orig["report_id"]
    assert report_after["wellness_summary"]["sleep_7d_avg_hours"] == orig_sleep_avg
    assert report_after["generated_at"] == report_orig["generated_at"]


# =============================================================================
# TEST G: Transaction rollback on failure — no partial commit
# =============================================================================
def test_transaction_rollback_on_persistence_failure(db_session: Session):
    user_id = "user-wk-001"

    # Simulate database error during commit
    with patch.object(db_session, "commit", side_effect=RuntimeError("Simulated DB connection error")):
        with pytest.raises(RuntimeError, match="Simulated DB connection error"):
            generate_and_persist_weekly_report(db_session, user_id)

    # Verify no dangling uncommitted report or notification was persisted
    reports = db_session.query(Report).filter(Report.user_id == user_id).all()
    notifs = db_session.query(Notification).filter(Notification.user_id == user_id).all()
    assert len(reports) == 0
    assert len(notifs) == 0


# =============================================================================
# Deterministic period key computation tests
# =============================================================================
def test_deterministic_weekly_period_calculation():
    d1 = datetime(2026, 9, 27, 15, 30, 0)
    k1, s1, e1 = get_weekly_period(d1)
    assert k1 == "2026-W39"
    assert s1 == "2026-09-20"
    assert e1 == "2026-09-27"

    d2 = datetime(2026, 1, 5, 8, 0, 0)
    k2, s2, e2 = get_weekly_period(d2)
    assert k2 == "2026-W02"
    assert s2 == "2025-12-29"
    assert e2 == "2026-01-05"
