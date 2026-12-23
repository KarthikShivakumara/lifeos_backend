from __future__ import annotations

import json
from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.core.deps import get_current_user, get_db
from app.models.health_snapshot import HealthSnapshotModel
from app.models.report import Report
from app.models.user import User
from app.schemas.report import ReportCreate, ReportRead
from app.services.pdf_report_service import generate_clinical_health_pdf
from app.services.reports import (
    create_report,
    get_report_by_id,
    get_report_data,
    get_reports,
)

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.post("", response_model=ReportRead, summary="Create Report")
def create(
    payload: ReportCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Report:
    return create_report(
        db=db,
        user_id=current_user.id,
        report_type=payload.report_type,
        title=payload.title,
        summary=payload.summary or "",
        summary_text=payload.summary_text,
        period_key=payload.period_key,
        period_start=payload.period_start,
        period_end=payload.period_end,
        data_json=payload.data_json,
        file_url=payload.file_url,
    )


@router.get("", response_model=list[ReportRead], summary="List Reports with Optional Filtering")
def list_reports(
    report_type: str | None = None,
    period_key: str | None = None,
    limit: int = 50,
    offset: int = 0,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[Report]:
    """Retrieves user's historical reports with optional filtering by report_type and period_key."""
    return get_reports(
        db=db,
        user_id=current_user.id,
        report_type=report_type,
        period_key=period_key,
        limit=limit,
        offset=offset,
    )


@router.get("/{report_id}", response_model=ReportRead, summary="Get Report by ID")
def get_report(
    report_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Report:
    """Retrieves an existing persisted report by ID scoped to the authenticated user."""
    report = get_report_by_id(db=db, user_id=current_user.id, report_id=report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' not found for the authenticated user.",
        )
    return report


@router.get("/{report_id}/data", summary="Get Persisted Report Structured Data")
def get_report_payload(
    report_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retrieves and decodes the stored data_json payload for a persisted report."""
    report = get_report_by_id(db=db, user_id=current_user.id, report_id=report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' not found for the authenticated user.",
        )
    data = get_report_data(report)
    if data is None:
        if report.data_json:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to decode stored report data for report '{report_id}'.",
            )
        return {
            "report_id": report.id,
            "user_id": report.user_id,
            "report_type": report.report_type,
            "title": report.title,
            "summary_text": report.summary_text or report.summary,
        }
    return data



@router.get("/{snapshot_id}/pdf", summary="Generate & Download Clinical Health Summary PDF")
def download_report_pdf(
    snapshot_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Generates a downloadable, publication-grade clinical summary PDF for a given health assessment snapshot."""
    snapshot = None
    if snapshot_id == "latest":
        snapshot = (
            db.query(HealthSnapshotModel)
            .filter_by(user_id=current_user.id)
            .order_by(HealthSnapshotModel.created_at.desc())
            .first()
        )
    else:
        snapshot = (
            db.query(HealthSnapshotModel)
            .filter_by(id=snapshot_id, user_id=current_user.id)
            .first()
        )

    if snapshot is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Health snapshot '{snapshot_id}' not found for the authenticated user.",
        )

    try:
        disease_results = json.loads(snapshot.disease_results_json) if snapshot.disease_results_json else {}
    except Exception:
        disease_results = {}
    try:
        risk_fusion = json.loads(snapshot.risk_fusion_json) if snapshot.risk_fusion_json else {}
    except Exception:
        risk_fusion = {}
    try:
        recommendations = json.loads(snapshot.recommendations_json) if snapshot.recommendations_json else []
    except Exception:
        recommendations = []

    snap_data = {
        "id": snapshot.id,
        "timestamp": snapshot.timestamp,
        "disease_results": disease_results,
        "risk_fusion": risk_fusion,
        "recommendations": recommendations,
    }

    user_name = current_user.full_name or "LifeOS Patient"
    user_email = current_user.email or "patient@lifeos.health"

    pdf_bytes = generate_clinical_health_pdf(user_name, user_email, snap_data)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="LifeOS_Clinical_Report_{snapshot_id}.pdf"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )
