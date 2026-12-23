from __future__ import annotations

import json
import logging
from typing import Any
from sqlalchemy.orm import Session

from app.models.report import Report

logger = logging.getLogger("lifeos.services.reports")


def create_report(
    db: Session,
    user_id: str,
    report_type: str,
    title: str,
    summary: str = "",
    summary_text: str | None = None,
    period_key: str | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
    data_json: str | None = None,
    file_url: str | None = None,
) -> Report:
    text_content = summary_text or summary or ""
    report = Report(
        user_id=user_id,
        report_type=report_type,
        title=title,
        summary=text_content,
        summary_text=text_content,
        period_key=period_key,
        period_start=period_start,
        period_end=period_end,
        data_json=data_json,
        file_url=file_url,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def get_reports(
    db: Session,
    user_id: str,
    report_type: str | None = None,
    period_key: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Report]:
    """Retrieves user-scoped persisted reports ordered newest first."""
    query = db.query(Report).filter(Report.user_id == user_id)
    if report_type:
        query = query.filter(Report.report_type == report_type.upper().strip())
    if period_key:
        query = query.filter(Report.period_key == period_key.strip())

    return query.order_by(Report.created_at.desc(), Report.id.desc()).offset(offset).limit(limit).all()


def get_report_by_id(db: Session, user_id: str, report_id: str) -> Report | None:
    """Retrieves a single user-scoped report by ID."""
    return db.query(Report).filter(Report.id == report_id, Report.user_id == user_id).first()


def get_report_by_period(
    db: Session,
    user_id: str,
    report_type: str,
    period_key: str,
) -> Report | None:
    """Retrieves a single user-scoped report by report_type and period_key."""
    return (
        db.query(Report)
        .filter(
            Report.user_id == user_id,
            Report.report_type == report_type.upper().strip(),
            Report.period_key == period_key.strip(),
        )
        .first()
    )


def get_report_data(report: Report) -> dict[str, Any] | None:
    """Safely decodes and returns data_json dictionary from a report record."""
    if not report.data_json:
        return None
    try:
        return json.loads(report.data_json)
    except Exception as err:
        logger.warning("Failed to decode data_json for report %s: %s", report.id, err)
        return None


