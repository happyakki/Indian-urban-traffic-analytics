from __future__ import annotations

from datetime import datetime, timedelta

from src.event_engine import (
    detect_congestion_events,
    detect_lane_change_events,
    detect_overspeed_events,
    detect_wrong_way_events,
)
from src.schemas import TrackSample


def sample_at(second: int, speed: float, lane: int = 1, heading: float = 180.0, track_id: int = 1) -> TrackSample:
    return TrackSample(
        track_id=track_id,
        camera_id="cam",
        timestamp=datetime(2026, 6, 2, 10, 0, 0) + timedelta(seconds=second),
        lat=12.0,
        lon=77.0,
        speed_kmh=speed,
        heading_deg=heading,
        lane_number=lane,
        vehicle_type="car",
    )


def test_detect_overspeed_event_after_min_duration() -> None:
    samples = [sample_at(0, 61), sample_at(1, 62), sample_at(2, 70), sample_at(3, 40)]

    events = detect_overspeed_events(
        samples,
        speed_limits_by_lane={1: 50},
        overspeed_margin_kmh=5,
        min_duration_sec=2,
    )

    assert len(events) == 1
    assert events[0].event_type == "overspeed"
    assert events[0].details["max_speed_kmh"] == 70


def test_detect_lane_change_when_lanes_are_stable() -> None:
    samples = [sample_at(i, 30, lane=1) for i in range(5)]
    samples += [sample_at(i + 5, 30, lane=2) for i in range(5)]

    events = detect_lane_change_events(samples, min_lane_dwell_samples=3)

    assert len(events) == 1
    assert events[0].details == {"from_lane": 1, "to_lane": 2}


def test_detect_wrong_way_event() -> None:
    samples = [sample_at(i, 30, heading=10) for i in range(4)]

    events = detect_wrong_way_events(samples, {1: (150, 210)}, min_duration_sec=2)

    assert len(events) == 1
    assert events[0].event_type == "wrong_way"


def test_detect_congestion_event() -> None:
    samples = [
        sample_at(0, 8, track_id=1),
        sample_at(5, 10, track_id=2),
        sample_at(10, 12, track_id=3),
    ]

    events = detect_congestion_events(samples, min_vehicle_count=3)

    assert len(events) == 1
    assert events[0].details["vehicle_count"] == 3
