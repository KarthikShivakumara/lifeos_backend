from __future__ import annotations

import json
import pytest
from datetime import datetime
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base
from app.models.report import Report
from app.models.user import User
from app.services.reports import create_report


@pytest.fixture
def db_session() -> Session:
    """Provides a fresh in-memory SQLite database session with all tables created."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = session_factory()

    # Create two test users
    u1 = User(
        id="user-rpt-001",
        email="user1@lifeos.test",
        password_hash="hash_pw_1",
        full_name="Report User 1",
    )
    u2 = User(
        id="user-rpt-002",
        email="user2@lifeos.test",
        password_hash="hash_pw_2",
        full_name="Report User 2",
    )
    session.add_all([u1, u2])
    session.commit()

    yield session
    session.close()


def test_report_model_creation_with_longitudinal_fields(db_session: Session):
    """Test creating and persisting a Report with all new longitudinal fields."""
    sample_payload = {
        "algorithm_version": "1.0.0",
        "wellness_summary": {"sleep_7d_avg_hours": 7.4, "steps_7d_avg": 8200},
        "sleep_trend": "IMPROVING",
        "activity_trend": "STABLE",
        "improvements": ["systolic_bp", "sleep_hours"],
        "declines": [],
    }

    rpt = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W38",
        period_start="2026-09-14",
        period_end="2026-09-21",
        title="Weekly Health Summary: 2026-W38",
        summary_text="Weekly health summary shows improving sleep and stable step count.",
        data_json=json.dumps(sample_payload),
    )
    db_session.add(rpt)
    db_session.commit()
    db_session.refresh(rpt)

    assert rpt.id is not None
    assert rpt.user_id == "user-rpt-001"
    assert rpt.report_type == "WEEKLY"
    assert rpt.period_key == "2026-W38"
    assert rpt.period_start == "2026-09-14"
    assert rpt.period_end == "2026-09-21"
    assert rpt.title == "Weekly Health Summary: 2026-W38"
    assert "improving sleep" in rpt.summary_text
    assert rpt.created_at is not None

    # Check payload property deserialization
    assert rpt.payload is not None
    assert rpt.payload["algorithm_version"] == "1.0.0"
    assert rpt.payload["wellness_summary"]["sleep_7d_avg_hours"] == 7.4


def test_report_unique_constraint_same_user_period(db_session: Session):
    """Test that UNIQUE(user_id, report_type, period_key) prevents duplicate generation."""
    rpt1 = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W38",
        period_start="2026-09-14",
        period_end="2026-09-21",
        title="First Weekly Report",
        summary_text="Original weekly report",
    )
    db_session.add(rpt1)
    db_session.commit()

    # Attempt inserting a duplicate report for the exact same user, type, and period
    rpt2 = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W38",
        period_start="2026-09-14",
        period_end="2026-09-21",
        title="Duplicate Weekly Report",
        summary_text="Attempted duplicate",
    )
    db_session.add(rpt2)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_report_unique_constraint_allows_different_users_same_period(db_session: Session):
    """Test that different users can each have a report for the same period."""
    rpt_u1 = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W38",
        period_start="2026-09-14",
        period_end="2026-09-21",
        title="User 1 Weekly Report",
    )
    rpt_u2 = Report(
        user_id="user-rpt-002",
        report_type="WEEKLY",
        period_key="2026-W38",
        period_start="2026-09-14",
        period_end="2026-09-21",
        title="User 2 Weekly Report",
    )
    db_session.add_all([rpt_u1, rpt_u2])
    db_session.commit()

    assert rpt_u1.id != rpt_u2.id
    assert rpt_u1.user_id == "user-rpt-001"
    assert rpt_u2.user_id == "user-rpt-002"


def test_report_unique_constraint_allows_different_periods_same_user(db_session: Session):
    """Test that a user can have multiple reports across different period keys."""
    rpt_w37 = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W37",
        period_start="2026-09-07",
        period_end="2026-09-14",
        title="Week 37 Report",
    )
    rpt_w38 = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W38",
        period_start="2026-09-14",
        period_end="2026-09-21",
        title="Week 38 Report",
    )
    db_session.add_all([rpt_w37, rpt_w38])
    db_session.commit()

    reports = db_session.query(Report).filter_by(user_id="user-rpt-001").all()
    assert len(reports) == 2


def test_report_unique_constraint_allows_different_types_same_period(db_session: Session):
    """Test that a user can have both WEEKLY and MONTHLY reports with the same period key format."""
    rpt_wk = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-09",
        title="Weekly Report",
    )
    rpt_mo = Report(
        user_id="user-rpt-001",
        report_type="MONTHLY",
        period_key="2026-09",
        title="Monthly Report",
    )
    db_session.add_all([rpt_wk, rpt_mo])
    db_session.commit()

    types = {r.report_type for r in db_session.query(Report).filter_by(user_id="user-rpt-001").all()}
    assert types == {"WEEKLY", "MONTHLY"}


def test_report_user_relationship_and_cascade(db_session: Session):
    """Test that reports are linked to User.reports and deleted on user cascade."""
    rpt = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        period_key="2026-W38",
        title="Cascade Test Report",
    )
    db_session.add(rpt)
    db_session.commit()

    user = db_session.query(User).filter_by(id="user-rpt-001").first()
    assert len(user.reports) == 1
    assert user.reports[0].title == "Cascade Test Report"

    # Delete user and verify report is cascaded
    db_session.delete(user)
    db_session.commit()

    remaining_reports = db_session.query(Report).filter_by(user_id="user-rpt-001").all()
    assert len(remaining_reports) == 0


def test_report_json_payload_roundtrip_with_algorithm_version(db_session: Session):
    """Test that complex nested payload with algorithm_version round-trips losslessly."""
    payload_dict = {
        "algorithm_version": "1.0.0",
        "month_name": "September 2026",
        "clinical_changes": {"systolic_bp": "OPTIMAL", "glucose": "OPTIMAL"},
        "wellness_changes": {
            "sleep_30d_avg": 7.1,
            "steps_30d_avg": 6420,
            "stress_30d_avg_index": 38.5,
        },
        "consistency_score": 0.88,
        "recommendation_adherence_rate": 0.75,
        "key_focus_areas": ["Maintain consistent sleep", "Sustain daily steps"],
    }

    rpt = Report(
        user_id="user-rpt-001",
        report_type="MONTHLY",
        period_key="2026-09",
        title="Monthly Health Review - September 2026",
        summary_text="Stable overall wellness indicators across September.",
        data_json=json.dumps(payload_dict),
    )
    db_session.add(rpt)
    db_session.commit()

    retrieved = db_session.query(Report).filter_by(id=rpt.id).first()
    assert retrieved is not None
    assert retrieved.payload["algorithm_version"] == "1.0.0"
    assert retrieved.payload["consistency_score"] == 0.88
    assert retrieved.payload["recommendation_adherence_rate"] == 0.75
    assert len(retrieved.payload["key_focus_areas"]) == 2


def test_report_backward_compatibility_generic_creation(db_session: Session):
    """Test that legacy/generic report creation without longitudinal fields remains 100% functional."""
    # Using create_report helper with legacy arguments
    rpt = create_report(
        db=db_session,
        user_id="user-rpt-001",
        report_type="CLINICAL_SNAPSHOT",
        title="Legacy Point-in-time Report",
        summary="Legacy summary blurb",
    )
    assert rpt.id is not None
    assert rpt.period_key is None
    assert rpt.period_start is None
    assert rpt.period_end is None
    assert rpt.summary == "Legacy summary blurb"
    assert rpt.summary_text == "Legacy summary blurb"
    assert rpt.data_json is None


def test_report_required_field_validation(db_session: Session):
    """Test that omitting required fields (e.g. title) raises an IntegrityError."""
    rpt = Report(
        user_id="user-rpt-001",
        report_type="WEEKLY",
        # title is omitted (nullable=False)
    )
    db_session.add(rpt)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
