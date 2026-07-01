from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class TrackSample:
    track_id: int
    camera_id: str
    timestamp: datetime
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: float
    lane_number: int | None
    vehicle_type: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class GeneratedEvent:
    camera_id: str
    event_type: str
    time_start: datetime
    time_end: datetime | None
    lat: float | None
    lon: float | None
    track_id: int | None = None
    lane_number: int | None = None
    vehicle_type: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
