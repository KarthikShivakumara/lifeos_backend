from sqlalchemy.orm import Session

from app.models.sensor_data import SensorData
from app.schemas.sensor import SensorDataCreate


def ingest_sensor_reading(db: Session, user_id: str, payload: SensorDataCreate) -> SensorData:
    sensor = SensorData(
        user_id=user_id,
        device_id=payload.device_id,
        sensor_type=payload.sensor_type,
        value=payload.value,
        unit=payload.unit,
        metadata_json=payload.metadata_json,
        recorded_at=payload.recorded_at,
    )
    db.add(sensor)
    db.commit()
    db.refresh(sensor)
    return sensor


def ingest_sensor_batch(db: Session, user_id: str, payloads: list[SensorDataCreate]) -> list[SensorData]:
    records: list[SensorData] = []
    for payload in payloads:
        existing = None
        if payload.recorded_at is not None:
            existing = (
                db.query(SensorData)
                .filter(
                    SensorData.user_id == user_id,
                    SensorData.sensor_type == payload.sensor_type,
                    SensorData.device_id == payload.device_id,
                    SensorData.recorded_at == payload.recorded_at,
                )
                .first()
            )
        if existing is not None:
            existing.value = payload.value
            existing.unit = payload.unit
            existing.metadata_json = payload.metadata_json
            records.append(existing)
        else:
            sensor = SensorData(
                user_id=user_id,
                device_id=payload.device_id,
                sensor_type=payload.sensor_type,
                value=payload.value,
                unit=payload.unit,
                metadata_json=payload.metadata_json,
                recorded_at=payload.recorded_at,
            )
            db.add(sensor)
            records.append(sensor)
    db.commit()
    for rec in records:
        db.refresh(rec)
    return records

