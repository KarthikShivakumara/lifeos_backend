from datetime import datetime

from pydantic import BaseModel

from app.schemas.common import ORMModel


class ReportRead(ORMModel):
    id: str
    user_id: str
    report_type: str
    title: str
    summary: str | None = None
    summary_text: str | None = None
    period_key: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    data_json: str | None = None
    file_url: str | None = None
    created_at: datetime


class ReportCreate(BaseModel):
    report_type: str
    title: str
    summary: str | None = None
    summary_text: str | None = None
    period_key: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    data_json: str | None = None
    file_url: str | None = None
