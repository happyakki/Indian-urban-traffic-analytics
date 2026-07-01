from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Iterable

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.schemas import GeneratedEvent, TrackSample

Base = declarative_base()


class Vehicle(Base):
    __tablename__ = "vehicles"
    __table_args__ = (UniqueConstraint("track_id", "camera_id"),)

    id = Column(Integer, primary_key=True)
    track_id = Column(Integer, nullable=False)
    camera_id = Column(String, nullable=False, index=True)
    first_seen_time = Column(DateTime, nullable=False)
    last_seen_time = Column(DateTime, nullable=False)
    vehicle_type = Column(String, nullable=True)
    max_speed_kmh = Column(Float, nullable=True)
    avg_speed_kmh = Column(Float, nullable=True)
    total_distance_m = Column(Float, nullable=True)
    num_lane_changes = Column(Integer, default=0)


class Sample(Base):
    __tablename__ = "samples"

    id = Column(Integer, primary_key=True)
    track_id = Column(Integer, nullable=False, index=True)
    camera_id = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    speed_kmh = Column(Float, nullable=False)
    heading_deg = Column(Float, nullable=False)
    lane_number = Column(Integer, nullable=True)
    vehicle_type = Column(String, nullable=True)
    confidence = Column(Float, nullable=True)


class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True)
    track_id = Column(Integer, nullable=True, index=True)
    camera_id = Column(String, nullable=False, index=True)
    event_type = Column(String, nullable=False, index=True)
    time_start = Column(DateTime, nullable=False, index=True)
    time_end = Column(DateTime, nullable=True)
    lat = Column(Float, nullable=True)
    lon = Column(Float, nullable=True)
    lane_number = Column(Integer, nullable=True)
    vehicle_type = Column(String, nullable=True)
    details_json = Column(Text, nullable=False, default="{}")


def create_session_factory(database_url: str = "sqlite:///data/traffic.db") -> sessionmaker[Session]:
    if database_url.startswith("sqlite:///"):
        db_path = Path(database_url.replace("sqlite:///", "", 1))
        if db_path.parent != Path("."):
            db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


def insert_samples(session: Session, samples: Iterable[TrackSample]) -> None:
    session.add_all(
        Sample(
            track_id=sample.track_id,
            camera_id=sample.camera_id,
            timestamp=sample.timestamp,
            lat=sample.lat,
            lon=sample.lon,
            speed_kmh=sample.speed_kmh,
            heading_deg=sample.heading_deg,
            lane_number=sample.lane_number,
            vehicle_type=sample.vehicle_type,
            confidence=sample.confidence,
        )
        for sample in samples
    )


def insert_events(session: Session, events: Iterable[GeneratedEvent]) -> None:
    session.add_all(
        Event(
            track_id=event.track_id,
            camera_id=event.camera_id,
            event_type=event.event_type,
            time_start=event.time_start,
            time_end=event.time_end,
            lat=event.lat,
            lon=event.lon,
            lane_number=event.lane_number,
            vehicle_type=event.vehicle_type,
            details_json=json.dumps(event.details),
        )
        for event in events
    )


def upsert_vehicle_summary(
    session: Session,
    track_id: int,
    camera_id: str,
    samples: list[TrackSample],
    total_distance_m: float = 0.0,
    num_lane_changes: int = 0,
) -> Vehicle:
    if not samples:
        raise ValueError("samples cannot be empty")

    vehicle = (
        session.query(Vehicle)
        .filter(Vehicle.track_id == track_id, Vehicle.camera_id == camera_id)
        .one_or_none()
    )
    speeds = [sample.speed_kmh for sample in samples]
    if vehicle is None:
        vehicle = Vehicle(track_id=track_id, camera_id=camera_id)
        session.add(vehicle)

    vehicle.first_seen_time = min(sample.timestamp for sample in samples)
    vehicle.last_seen_time = max(sample.timestamp for sample in samples)
    vehicle.vehicle_type = next((sample.vehicle_type for sample in samples if sample.vehicle_type), None)
    vehicle.max_speed_kmh = max(speeds)
    vehicle.avg_speed_kmh = sum(speeds) / len(speeds)
    vehicle.total_distance_m = total_distance_m
    vehicle.num_lane_changes = num_lane_changes
    return vehicle
