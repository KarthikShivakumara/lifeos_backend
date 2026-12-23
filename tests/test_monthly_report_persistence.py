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
from app.models.adaptive import HealthEvent, RecommendationFeedback, UserBaseline
from app.models.notification import Notification
from app.models.report import Report
from app.models.user import User
from app.schemas.adaptive import MonthlyHealthReportResponse
from app.services.adaptive.report_service import (
    generate_and_persist_monthly_report,
    generate_monthly_report,
    get_monthly_period,
    get_or_create_monthly_report,
    get_persisted_monthly_report,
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

    # Create two test users
    u1 = User(
        id="user-mo-001",
        email="user1_mo@lifeos.test",
        password_hash="hash_pw_1",
        full_name="Monthly User Alpha",
    )
    u2 = User(
        id="user-mo-002",
        email="user2_mo@lifeos.test",
        password_hash="hash_pw_2",
        full_name="Monthly User Beta",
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
        return db_session.query(User).filter(User.id == "user-mo-001").first()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_get_current_user

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_first_monthly_request_creates_single_report_row(db_session: Session):
    """Requirement A: First monthly request creates exactly one Report row and one notification."""
    initial_reports = db_session.query(Report).count()
    initial_notifs = db_session.query(Notification).count()
    assert initial_reports == 0
    assert initial_notifs == 0

    report = generate_monthly_report(db_session, "user-mo-001")

    assert report is not None
    assert report["user_id"] == "user-mo-001"
    assert report["report_id"].startswith("mo-")

    # Verify database persistence
    reports_in_db = db_session.query(Report).filter(Report.user_id == "user-mo-001").all()
    assert len(reports_in_db) == 1
    persisted = reports_in_db[0]
    assert persisted.id == report["report_id"]
    assert persisted.report_type == "MONTHLY"
    assert persisted.period_key is not None

    # Verify notification created
    notifs_in_db = db_session.query(Notification).filter(Notification.user_id == "user-mo-001").all()
    assert len(notifs_in_db) == 1
    assert notifs_in_db[0].type == "REPORT_READY"


def test_second_request_same_user_period_idempotency(db_session: Session):
    """Requirement B: Second request for same user/month returns same report ID, no duplicate rows, no duplicate notifications."""
    test_dt = datetime(2026, 9, 15, 12, 0, 0)

    # First request
    report1 = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)
    r1_id = report1["report_id"]

    reports_count_after_first = db_session.query(Report).filter(Report.user_id == "user-mo-001").count()
    notifs_count_after_first = db_session.query(Notification).filter(Notification.user_id == "user-mo-001").count()
    assert reports_count_after_first == 1
    assert notifs_count_after_first == 1

    # Second request for same period
    report2 = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)
    assert report2["report_id"] == r1_id

    # Count must remain 1
    reports_count_after_second = db_session.query(Report).filter(Report.user_id == "user-mo-001").count()
    notifs_count_after_second = db_session.query(Notification).filter(Notification.user_id == "user-mo-001").count()
    assert reports_count_after_second == 1
    assert notifs_count_after_second == 1


def test_multi_user_isolation_same_month(db_session: Session):
    """Requirement C: Two different users can have separate reports for the same month."""
    test_dt = datetime(2026, 9, 15, 12, 0, 0)

    report_u1 = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)
    report_u2 = generate_monthly_report(db_session, "user-mo-002", dt=test_dt)

    assert report_u1["user_id"] == "user-mo-001"
    assert report_u2["user_id"] == "user-mo-002"
    assert report_u1["report_id"] != report_u2["report_id"]

    # Verify both reports exist in db
    p_key, _, _, _ = get_monthly_period(test_dt)
    u1_db = db_session.query(Report).filter(Report.user_id == "user-mo-001", Report.period_key == p_key).first()
    u2_db = db_session.query(Report).filter(Report.user_id == "user-mo-002", Report.period_key == p_key).first()

    assert u1_db is not None
    assert u2_db is not None
    assert u1_db.id == report_u1["report_id"]
    assert u2_db.id == report_u2["report_id"]


def test_full_json_roundtrip_preserves_all_fields(db_session: Session):
    """Requirement D: Full JSON round-trip preserves all monthly fields."""
    test_dt = datetime(2026, 9, 20, 10, 0, 0)
    created = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)

    # Retrieve directly through persistence lookup
    p_key, _, _, _ = get_monthly_period(test_dt)
    retrieved = get_persisted_monthly_report(db_session, "user-mo-001", p_key)

    assert retrieved is not None
    assert retrieved["report_id"] == created["report_id"]
    assert retrieved["user_id"] == "user-mo-001"
    assert retrieved["month_name"] == "September 2026"
    assert "clinical_changes" in retrieved
    assert "wellness_changes" in retrieved
    assert "consistency_score" in retrieved
    assert "key_focus_areas" in retrieved
    assert "summary_text" in retrieved
    assert "disclaimer" in retrieved
    assert retrieved["algorithm_version"] == "1.0.0"
    assert retrieved["disclaimer"] == created["disclaimer"]
    assert retrieved["summary_text"] == created["summary_text"]


def test_no_recommendation_feedback_preserves_none(db_session: Session):
    """Requirement E: When no recommendation feedback exists, recommendation_adherence_rate is None (never 0, 0.0, or fabricated)."""
    test_dt = datetime(2026, 9, 20, 10, 0, 0)
    report = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)

    assert report["recommendation_adherence_rate"] is None

    p_key, _, _, _ = get_monthly_period(test_dt)
    persisted_record = db_session.query(Report).filter(Report.user_id == "user-mo-001", Report.period_key == p_key).first()
    data = json.loads(persisted_record.data_json)
    assert data["recommendation_adherence_rate"] is None

    # Check deserialized retrieval
    retrieved = get_persisted_monthly_report(db_session, "user-mo-001", p_key)
    assert retrieved["recommendation_adherence_rate"] is None

    # Validate against Pydantic schema
    validated = MonthlyHealthReportResponse(**retrieved)
    assert validated.recommendation_adherence_rate is None


def test_genuine_feedback_preserves_exact_numeric_adherence(db_session: Session):
    """Requirement F: Genuine feedback yields exact numeric adherence preserved through persistence."""
    test_dt = datetime(2026, 9, 20, 10, 0, 0)

    # 4 feedbacks within past 30 days: 3 completed/accepted, 1 dismissed -> 0.75
    fb1 = RecommendationFeedback(user_id="user-mo-001", recommendation_id="r1", action="COMPLETED", timestamp=test_dt - timedelta(days=2))
    fb2 = RecommendationFeedback(user_id="user-mo-001", recommendation_id="r2", action="ACCEPTED", timestamp=test_dt - timedelta(days=5))
    fb3 = RecommendationFeedback(user_id="user-mo-001", recommendation_id="r3", action="COMPLETED", timestamp=test_dt - timedelta(days=10))
    fb4 = RecommendationFeedback(user_id="user-mo-001", recommendation_id="r4", action="DISMISSED", timestamp=test_dt - timedelta(days=15))
    db_session.add_all([fb1, fb2, fb3, fb4])
    db_session.commit()

    report = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)
    assert report["recommendation_adherence_rate"] == 0.75

    p_key, _, _, _ = get_monthly_period(test_dt)
    retrieved = get_persisted_monthly_report(db_session, "user-mo-001", p_key)
    assert retrieved["recommendation_adherence_rate"] == 0.75

    validated = MonthlyHealthReportResponse(**retrieved)
    assert validated.recommendation_adherence_rate == 0.75


def test_historical_immutability_post_persistence(db_session: Session):
    """Requirement G: Adding later health/wellness/feedback data after persistence must NOT mutate previously stored snapshot."""
    test_dt = datetime(2026, 9, 10, 12, 0, 0)
    initial_report = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)
    initial_consistency = initial_report["consistency_score"]
    initial_adherence = initial_report["recommendation_adherence_rate"]

    # Now add subsequent events & feedback
    new_event = HealthEvent(
        user_id="user-mo-001",
        event_type="SLEEP_RECORDED",
        payload={"sleep_hours": 12.0},
        timestamp=datetime(2026, 9, 12, 12, 0, 0),
        source="device",
    )
    new_fb = RecommendationFeedback(
        user_id="user-mo-001",
        recommendation_id="r99",
        action="COMPLETED",
        timestamp=datetime(2026, 9, 12, 12, 0, 0),
    )
    db_session.add_all([new_event, new_fb])
    db_session.commit()

    # Re-retrieve report for the same period
    retrieved_report = generate_monthly_report(db_session, "user-mo-001", dt=test_dt)

    assert retrieved_report["report_id"] == initial_report["report_id"]
    assert retrieved_report["consistency_score"] == initial_consistency
    assert retrieved_report["recommendation_adherence_rate"] == initial_adherence


def test_transaction_rollback_on_persistence_failure(db_session: Session):
    """Requirement H: Failed persistence operation must cleanly rollback and leave 0 orphan rows."""
    test_dt = datetime(2026, 9, 15, 12, 0, 0)

    with patch.object(db_session, "commit", side_effect=RuntimeError("Simulated database write crash")):
        with pytest.raises(RuntimeError, match="Simulated database write crash"):
            generate_and_persist_monthly_report(db_session, "user-mo-001", dt=test_dt)

    # Ensure no partial/orphaned Report or Notification committed
    assert db_session.query(Report).count() == 0
    assert db_session.query(Notification).count() == 0


def test_deterministic_monthly_period_calculation():
    """Requirement I: Validates deterministic monthly period formatting and boundary dates."""
    dt1 = datetime(2026, 9, 15, 14, 30, 0)
    period_key1, p_start1, p_end1, month_name1 = get_monthly_period(dt1)
    assert period_key1 == "2026-09"
    assert month_name1 == "September 2026"
    assert p_start1 == "2026-09-01"
    assert p_end1 == "2026-09-30"

    # February in leap year vs non-leap year
    dt_feb_leap = datetime(2024, 2, 10)
    period_key2, p_start2, p_end2, month_name2 = get_monthly_period(dt_feb_leap)
    assert period_key2 == "2024-02"
    assert month_name2 == "February 2024"
    assert p_start2 == "2024-02-01"
    assert p_end2 == "2024-02-29"

    dt_feb_nonleap = datetime(2025, 2, 10)
    period_key3, p_start3, p_end3, month_name3 = get_monthly_period(dt_feb_nonleap)
    assert period_key3 == "2025-02"
    assert month_name3 == "February 2025"
    assert p_start3 == "2025-02-01"
    assert p_end3 == "2025-02-28"


def test_monthly_report_api_endpoint(client: TestClient, db_session: Session):
    """Verifies that GET /api/v1/adaptive/reports/monthly functions with MonthlyHealthReportResponse."""
    response = client.get("/api/v1/adaptive/reports/monthly")
    assert response.status_code == 200
    data = response.json()

    assert "report_id" in data
    assert data["report_id"].startswith("mo-")
    assert data["user_id"] == "user-mo-001"
    assert "consistency_score" in data
    assert "clinical_changes" in data
    assert "wellness_changes" in data
    assert "summary_text" in data
    assert "disclaimer" in data

    # Call endpoint again to verify cached snapshot is returned
    response2 = client.get("/api/v1/adaptive/reports/monthly")
    assert response2.status_code == 200
    data2 = response2.json()
    assert data2["report_id"] == data["report_id"]
