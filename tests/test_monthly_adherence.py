"""
Unit Tests for Authentic Monthly Recommendation Adherence.
Tests Task 2 removal of hardcoded adherence rate for LifeOS.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base
from app.models.adaptive import RecommendationFeedback
from app.models.user import User
from app.schemas.adaptive import MonthlyHealthReportResponse
from app.services.adaptive.report_service import generate_monthly_report


@pytest.fixture
def db_session() -> Session:
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = session_factory()

    # Create test user
    u = User(id="user-adherence-test", email="adherence@lifeos.ai", password_hash="hashed_123", full_name="Adherence Tester")
    session.add(u)
    session.commit()

    yield session
    session.close()


def test_monthly_adherence_no_feedback_data_returns_none(db_session: Session):
    """When no authentic feedback records exist, adherence rate must be None, NOT hardcoded."""
    report = generate_monthly_report(db_session, "user-adherence-test")
    assert report["recommendation_adherence_rate"] is None

    # Validate against Pydantic schema
    validated = MonthlyHealthReportResponse(**report)
    assert validated.recommendation_adherence_rate is None


def test_monthly_adherence_calculated_from_real_feedback(db_session: Session):
    """Calculates adherence rate as (COMPLETED + ACCEPTED) / total feedbacks in 30-day window."""
    now = datetime.utcnow()
    # 4 feedback items within past 30 days: 2 COMPLETED, 1 ACCEPTED, 1 DISMISSED
    feedbacks = [
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-1", action="COMPLETED", timestamp=now - timedelta(days=5)),
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-2", action="ACCEPTED", timestamp=now - timedelta(days=10)),
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-3", action="COMPLETED", timestamp=now - timedelta(days=15)),
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-4", action="DISMISSED", timestamp=now - timedelta(days=20)),
    ]
    db_session.add_all(feedbacks)
    db_session.commit()

    report = generate_monthly_report(db_session, "user-adherence-test")
    # 3 adherent actions out of 4 total = 0.75
    assert report["recommendation_adherence_rate"] == 0.75

    validated = MonthlyHealthReportResponse(**report)
    assert validated.recommendation_adherence_rate == 0.75


def test_monthly_adherence_excludes_feedback_older_than_30_days(db_session: Session):
    """Feedback records older than 30 days must be excluded from the monthly calculation."""
    now = datetime.utcnow()
    feedbacks = [
        # Older than 30 days: Should be ignored
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-old", action="COMPLETED", timestamp=now - timedelta(days=45)),
        # Within 30 days: 1 DISMISSED
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-recent", action="DISMISSED", timestamp=now - timedelta(days=12)),
    ]
    db_session.add_all(feedbacks)
    db_session.commit()

    report = generate_monthly_report(db_session, "user-adherence-test")
    # Only 1 feedback in 30d window, 0 adherent actions -> 0.0
    assert report["recommendation_adherence_rate"] == 0.0

    validated = MonthlyHealthReportResponse(**report)
    assert validated.recommendation_adherence_rate == 0.0


def test_monthly_adherence_100_percent(db_session: Session):
    """All completed feedbacks in window yields 1.0 adherence."""
    now = datetime.utcnow()
    feedbacks = [
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-1", action="COMPLETED", timestamp=now - timedelta(days=2)),
        RecommendationFeedback(user_id="user-adherence-test", recommendation_id="rec-2", action="COMPLETED", timestamp=now - timedelta(days=7)),
    ]
    db_session.add_all(feedbacks)
    db_session.commit()

    report = generate_monthly_report(db_session, "user-adherence-test")
    assert report["recommendation_adherence_rate"] == 1.0

    validated = MonthlyHealthReportResponse(**report)
    assert validated.recommendation_adherence_rate == 1.0
