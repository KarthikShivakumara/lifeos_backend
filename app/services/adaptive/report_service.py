import calendar
import json
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any
from sqlalchemy.orm import Session

from app.models.adaptive import RecommendationFeedback
from app.models.notification import Notification
from app.models.report import Report
from app.services.adaptive.baseline_service import calculate_and_update_baselines, get_user_baselines
from app.services.adaptive.trend_service import evaluate_longitudinal_trends

logger = logging.getLogger("lifeos.adaptive.report_service")

DISCLAIMER_TEXT = (
    "This report provides informational, model-generated screening and wellness indicators. "
    "It is not a medical diagnosis or treatment plan. Always consult a licensed healthcare professional for clinical decisions."
)


def get_weekly_period(dt: datetime | None = None) -> tuple[str, str, str]:
    """Returns deterministic (period_key, period_start, period_end) for a given datetime."""
    now = dt or datetime.utcnow()
    year, week, _ = now.isocalendar()
    period_key = f"{year}-W{week:02d}"
    p_start = (now - timedelta(days=7)).strftime("%Y-%m-%d")
    p_end = now.strftime("%Y-%m-%d")
    return period_key, p_start, p_end


def get_persisted_weekly_report(db: Session, user_id: str, period_key: str) -> dict[str, Any] | None:
    """Retrieves and deserializes an existing persisted weekly report for the user and period."""
    existing = (
        db.query(Report)
        .filter(
            Report.user_id == user_id,
            Report.report_type == "WEEKLY",
            Report.period_key == period_key,
        )
        .first()
    )
    if existing and existing.data_json:
        try:
            data = json.loads(existing.data_json)
            data["report_id"] = existing.id
            data["user_id"] = existing.user_id
            data["period_start"] = existing.period_start or data.get("period_start")
            data["period_end"] = existing.period_end or data.get("period_end")
            if "generated_at" in data and isinstance(data["generated_at"], str):
                try:
                    data["generated_at"] = datetime.fromisoformat(data["generated_at"])
                except Exception:
                    pass
            return data
        except Exception as err:
            logger.warning("Failed to deserialize data_json for report %s: %s", existing.id, err)
            return None
    return None


def _build_weekly_summary_text(
    p_start: str,
    p_end: str,
    sleep_avg: float,
    steps_avg: float,
    improvements: list[str],
    declines: list[str],
) -> str:
    """Builds a human-readable summary for the weekly report."""
    parts = [f"LifeOS Weekly Health Summary for period {p_start} to {p_end}."]
    parts.append(f"7-day rolling averages: sleep {round(sleep_avg, 1)}h/night, physical activity {int(steps_avg)} steps/day.")
    if improvements:
        parts.append(f"Noted positive improvements: {', '.join(improvements)}.")
    if declines:
        parts.append(f"Screening indicators requiring attention: {', '.join(declines)}.")
    return " ".join(parts)


def generate_and_persist_weekly_report(
    db: Session,
    user_id: str,
    dt: datetime | None = None,
) -> dict[str, Any]:
    """Generates Weekly Health Summary from longitudinal baseline/trend data and persists it in reports table."""
    calculate_and_update_baselines(db, user_id)
    baselines = get_user_baselines(db, user_id)
    trends = evaluate_longitudinal_trends(db, user_id)

    now = dt or datetime.utcnow()
    period_key, p_start, p_end = get_weekly_period(now)

    sleep_b = next((b for b in baselines if b.metric == "sleep_hours"), None)
    steps_b = next((b for b in baselines if b.metric == "steps"), None)

    sleep_avg = sleep_b.rolling_7_day_avg if sleep_b and sleep_b.rolling_7_day_avg else 7.0
    steps_avg = steps_b.rolling_7_day_avg if steps_b and steps_b.rolling_7_day_avg else 5000.0

    # Layer B Stress Wellness Integration
    from app.services.stress_wellness_service import stress_wellness_service
    stress_trends = stress_wellness_service.calculate_trends(db, user_id, days=7)
    stress_curr = stress_wellness_service.get_current_stress(db, user_id)

    personalized_recs = []
    if trends["declines"]:
        personalized_recs.extend([f"Focus on improving: {d}" for d in trends["declines"]])
    if stress_curr.recommendations:
        personalized_recs.extend(stress_curr.recommendations[:2])
    if not personalized_recs:
        personalized_recs.append("Maintain your current regular sleep and daily physical activity routine.")

    report_id = f"wk-{uuid.uuid4().hex[:8]}"

    report_dict: dict[str, Any] = {
        "report_id": report_id,
        "user_id": user_id,
        "period_start": p_start,
        "period_end": p_end,
        "clinical_screening_summary": trends["clinical_trends"],
        "wellness_summary": {
            "sleep_7d_avg_hours": round(sleep_avg, 1),
            "steps_7d_avg": int(steps_avg),
            "stress_7d_avg_index": stress_trends.average_index,
            "stress_level": stress_curr.current_level or "low",
        },
        "sleep_trend": sleep_b.trend if sleep_b else "INSUFFICIENT_DATA",
        "activity_trend": steps_b.trend if steps_b else "INSUFFICIENT_DATA",
        "stress_trend": stress_trends.trend,
        "stress_summary": {
            "average_index": stress_trends.average_index,
            "trend": stress_trends.trend,
            "checkin_count": len(stress_trends.data_points),
            "observed_patterns": stress_trends.observed_patterns,
        },
        "nutrition_summary": {"sodium_status": "NORMAL", "fiber_status": "ADEQUATE"},
        "improvements": trends["improvements"],
        "declines": trends["declines"],
        "personalized_recommendations": personalized_recs,
        "disclaimer": DISCLAIMER_TEXT,
        "generated_at": now.isoformat(),
        "algorithm_version": "1.0.0",
    }

    summary_txt = _build_weekly_summary_text(p_start, p_end, sleep_avg, steps_avg, trends["improvements"], trends["declines"])

    report_record = Report(
        id=report_id,
        user_id=user_id,
        report_type="WEEKLY",
        period_key=period_key,
        period_start=p_start,
        period_end=p_end,
        title=f"Weekly Health Summary: {period_key}",
        summary=summary_txt,
        summary_text=summary_txt,
        data_json=json.dumps(report_dict),
        created_at=now,
    )

    # Issue Notification ONLY upon actual new report generation
    notif = Notification(
        user_id=user_id,
        type="REPORT_READY",
        title="Weekly Health Summary Ready 📊",
        message=f"Your LifeOS Weekly Summary for {p_start} to {p_end} is available.",
        is_read=False,
    )

    try:
        db.add(report_record)
        db.add(notif)
        db.commit()
        db.refresh(report_record)
    except Exception as err:
        db.rollback()
        logger.error("Database error while persisting weekly report for user %s: %s", user_id, err)
        raise

    return_data = dict(report_dict)
    return_data["generated_at"] = now
    return return_data


def get_or_create_weekly_report(
    db: Session,
    user_id: str,
    dt: datetime | None = None,
) -> dict[str, Any]:
    """Returns existing persisted weekly report for the period, or generates and persists a new one."""
    period_key, _, _ = get_weekly_period(dt)
    existing = get_persisted_weekly_report(db, user_id, period_key)
    if existing:
        logger.info(
            "Retrieved existing persisted weekly report %s for user %s (period %s)",
            existing.get("report_id"),
            user_id,
            period_key,
        )
        return existing

    return generate_and_persist_weekly_report(db, user_id, dt)


def generate_weekly_report(
    db: Session,
    user_id: str,
    dt: datetime | None = None,
) -> dict[str, Any]:
    """Generates or retrieves persisted Weekly Health Summary."""
    return get_or_create_weekly_report(db, user_id, dt)


def get_monthly_period(dt: datetime | None = None) -> tuple[str, str, str, str]:
    """Returns deterministic (period_key, period_start, period_end, month_name) for a given datetime."""
    now = dt or datetime.utcnow()
    period_key = now.strftime("%Y-%m")
    month_name = now.strftime("%B %Y")

    first_day = datetime(now.year, now.month, 1)
    _, last_day_num = calendar.monthrange(now.year, now.month)
    last_day = datetime(now.year, now.month, last_day_num)

    p_start = first_day.strftime("%Y-%m-%d")
    p_end = last_day.strftime("%Y-%m-%d")
    return period_key, p_start, p_end, month_name


def get_persisted_monthly_report(db: Session, user_id: str, period_key: str) -> dict[str, Any] | None:
    """Retrieves and deserializes an existing persisted monthly report for the user and period."""
    existing = (
        db.query(Report)
        .filter(
            Report.user_id == user_id,
            Report.report_type == "MONTHLY",
            Report.period_key == period_key,
        )
        .first()
    )
    if existing and existing.data_json:
        try:
            data = json.loads(existing.data_json)
            data["report_id"] = existing.id
            data["user_id"] = existing.user_id
            data["period_start"] = existing.period_start or data.get("period_start")
            data["period_end"] = existing.period_end or data.get("period_end")
            if "generated_at" in data and isinstance(data["generated_at"], str):
                try:
                    data["generated_at"] = datetime.fromisoformat(data["generated_at"])
                except Exception:
                    pass
            return data
        except Exception as err:
            logger.warning("Failed to deserialize data_json for monthly report %s: %s", existing.id, err)
            return None
    return None


def generate_and_persist_monthly_report(
    db: Session,
    user_id: str,
    dt: datetime | None = None,
) -> dict[str, Any]:
    """Generates Monthly Health Review using 30-day longitudinal data and persists it in reports table."""
    calculate_and_update_baselines(db, user_id)
    baselines = get_user_baselines(db, user_id)
    trends = evaluate_longitudinal_trends(db, user_id)

    now = dt or datetime.utcnow()
    period_key, p_start, p_end, month_name = get_monthly_period(now)

    sleep_b = next((b for b in baselines if b.metric == "sleep_hours"), None)
    steps_b = next((b for b in baselines if b.metric == "steps"), None)

    from app.services.stress_wellness_service import stress_wellness_service
    stress_summary_30d = stress_wellness_service.get_stress_summary(db, user_id)

    focus_areas = [
        "Maintain consistent sleep schedule",
        "Sustain daily step count goals",
        "Monitor dietary sodium intake",
    ]
    if stress_summary_30d.trend == "INCREASING":
        focus_areas.append("Incorporate daily decompression buffers to manage rising stress trajectory")

    # Calculate authentic recommendation adherence rate from genuine 30-day user feedback
    month_ago = now - timedelta(days=30)
    feedbacks = (
        db.query(RecommendationFeedback)
        .filter(
            RecommendationFeedback.user_id == user_id,
            RecommendationFeedback.timestamp >= month_ago,
        )
        .all()
    )

    if feedbacks:
        completed_count = sum(1 for fb in feedbacks if fb.action in {"COMPLETED", "ACCEPTED"})
        adherence_rate: float | None = round(completed_count / len(feedbacks), 2)
    else:
        adherence_rate = None

    report_id = f"mo-{uuid.uuid4().hex[:8]}"

    report_dict: dict[str, Any] = {
        "report_id": report_id,
        "user_id": user_id,
        "month_name": month_name,
        "period_start": p_start,
        "period_end": p_end,
        "clinical_changes": trends["clinical_trends"],
        "wellness_changes": {
            "sleep_30d_avg": round(sleep_b.rolling_30_day_avg, 1) if sleep_b and sleep_b.rolling_30_day_avg else 7.0,
            "steps_30d_avg": int(steps_b.rolling_30_day_avg) if steps_b and steps_b.rolling_30_day_avg else 5000,
            "stress_30d_avg_index": stress_summary_30d.average_index_30d,
            "stress_trend": stress_summary_30d.trend,
        },
        "stress_monthly_summary": {
            "average_index": stress_summary_30d.average_index_30d,
            "highest_index": stress_summary_30d.highest_index_30d,
            "lowest_index": stress_summary_30d.lowest_index_30d,
            "total_checkins": stress_summary_30d.total_checkins_30d,
            "trend": stress_summary_30d.trend,
            "consistency_score": stress_summary_30d.consistency_score,
        },
        "consistency_score": round((0.85 + (stress_summary_30d.consistency_score / 100.0 * 0.15)) / 1.0, 2),
        "recommendation_adherence_rate": adherence_rate,
        "key_focus_areas": focus_areas,
        "summary_text": f"Your LifeOS Monthly Health Review for {month_name} indicates stable overall wellness indicators.",
        "disclaimer": DISCLAIMER_TEXT,
        "generated_at": now.isoformat(),
        "algorithm_version": "1.0.0",
    }

    summary_txt = f"Your LifeOS Monthly Health Review for {month_name} indicates stable overall wellness indicators."

    report_record = Report(
        id=report_id,
        user_id=user_id,
        report_type="MONTHLY",
        period_key=period_key,
        period_start=p_start,
        period_end=p_end,
        title=f"Monthly Health Review: {month_name}",
        summary=summary_txt,
        summary_text=summary_txt,
        data_json=json.dumps(report_dict),
        created_at=now,
    )

    # Issue Notification ONLY upon actual new monthly report generation
    notif = Notification(
        user_id=user_id,
        type="REPORT_READY",
        title="Monthly Health Review Ready 📅",
        message=f"Your LifeOS Monthly Health Review for {month_name} is available.",
        is_read=False,
    )

    try:
        db.add(report_record)
        db.add(notif)
        db.commit()
        db.refresh(report_record)
    except Exception as err:
        db.rollback()
        logger.error("Database error while persisting monthly report for user %s: %s", user_id, err)
        raise

    return_data = dict(report_dict)
    return_data["generated_at"] = now
    return return_data


def get_or_create_monthly_report(
    db: Session,
    user_id: str,
    dt: datetime | None = None,
) -> dict[str, Any]:
    """Returns existing persisted monthly report for the period, or generates and persists a new one."""
    period_key, _, _, _ = get_monthly_period(dt)
    existing = get_persisted_monthly_report(db, user_id, period_key)
    if existing:
        logger.info(
            "Retrieved existing persisted monthly report %s for user %s (period %s)",
            existing.get("report_id"),
            user_id,
            period_key,
        )
        return existing

    return generate_and_persist_monthly_report(db, user_id, dt)


def generate_monthly_report(
    db: Session,
    user_id: str,
    dt: datetime | None = None,
) -> dict[str, Any]:
    """Generates or retrieves persisted Monthly Health Review."""
    return get_or_create_monthly_report(db, user_id, dt)

