from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Iterable

from src.schemas import GeneratedEvent, TrackSample


def detect_overspeed_events(
    track_samples: list[TrackSample],
    speed_limits_by_lane: dict[int, float],
    default_speed_limit_kmh: float = 50.0,
    overspeed_margin_kmh: float = 5.0,
    min_duration_sec: float = 2.0,
) -> list[GeneratedEvent]:
    samples = sorted(track_samples, key=lambda sample: sample.timestamp)
    events: list[GeneratedEvent] = []
    segment: list[TrackSample] = []

    def limit_for(sample: TrackSample) -> float:
        if sample.lane_number is None:
            return default_speed_limit_kmh
        return speed_limits_by_lane.get(sample.lane_number, default_speed_limit_kmh)

    def flush() -> None:
        if not segment:
            return
        duration = (segment[-1].timestamp - segment[0].timestamp).total_seconds()
        if duration < min_duration_sec:
            return
        peak = max(segment, key=lambda sample: sample.speed_kmh)
        events.append(
            GeneratedEvent(
                track_id=peak.track_id,
                camera_id=peak.camera_id,
                event_type="overspeed",
                time_start=segment[0].timestamp,
                time_end=segment[-1].timestamp,
                lat=peak.lat,
                lon=peak.lon,
                lane_number=peak.lane_number,
                vehicle_type=peak.vehicle_type,
                details={
                    "max_speed_kmh": peak.speed_kmh,
                    "speed_limit_kmh": limit_for(peak),
                    "overspeed_margin_kmh": overspeed_margin_kmh,
                },
            )
        )

    for sample in samples:
        if sample.speed_kmh > limit_for(sample) + overspeed_margin_kmh:
            segment.append(sample)
            continue
        flush()
        segment = []
    flush()
    return events


def detect_lane_change_events(
    track_samples: list[TrackSample],
    min_lane_dwell_samples: int = 5,
) -> list[GeneratedEvent]:
    samples = [sample for sample in sorted(track_samples, key=lambda s: s.timestamp) if sample.lane_number]
    if len(samples) < min_lane_dwell_samples * 2:
        return []

    events: list[GeneratedEvent] = []
    previous_stable_lane = _stable_lane([sample.lane_number for sample in samples[:min_lane_dwell_samples]])

    for idx in range(min_lane_dwell_samples, len(samples) - min_lane_dwell_samples + 1):
        next_lane = _stable_lane(
            [sample.lane_number for sample in samples[idx : idx + min_lane_dwell_samples]]
        )
        if previous_stable_lane and next_lane and previous_stable_lane != next_lane:
            boundary = samples[idx]
            events.append(
                GeneratedEvent(
                    track_id=boundary.track_id,
                    camera_id=boundary.camera_id,
                    event_type="lane_change",
                    time_start=boundary.timestamp,
                    time_end=boundary.timestamp,
                    lat=boundary.lat,
                    lon=boundary.lon,
                    lane_number=next_lane,
                    vehicle_type=boundary.vehicle_type,
                    details={"from_lane": previous_stable_lane, "to_lane": next_lane},
                )
            )
            previous_stable_lane = next_lane
        elif next_lane:
            previous_stable_lane = next_lane

    return events


def detect_wrong_way_events(
    track_samples: list[TrackSample],
    allowed_heading_by_lane: dict[int, tuple[float, float]],
    min_duration_sec: float = 2.0,
) -> list[GeneratedEvent]:
    samples = sorted(track_samples, key=lambda sample: sample.timestamp)
    events: list[GeneratedEvent] = []
    segment: list[TrackSample] = []

    def is_wrong_way(sample: TrackSample) -> bool:
        if sample.lane_number is None or sample.lane_number not in allowed_heading_by_lane:
            return False
        start, end = allowed_heading_by_lane[sample.lane_number]
        return not _heading_in_range(sample.heading_deg, start, end)

    def flush() -> None:
        if not segment:
            return
        duration = (segment[-1].timestamp - segment[0].timestamp).total_seconds()
        if duration < min_duration_sec:
            return
        middle = segment[len(segment) // 2]
        events.append(
            GeneratedEvent(
                track_id=middle.track_id,
                camera_id=middle.camera_id,
                event_type="wrong_way",
                time_start=segment[0].timestamp,
                time_end=segment[-1].timestamp,
                lat=middle.lat,
                lon=middle.lon,
                lane_number=middle.lane_number,
                vehicle_type=middle.vehicle_type,
                details={
                    "heading_deg": middle.heading_deg,
                    "allowed_heading_range": allowed_heading_by_lane.get(middle.lane_number),
                },
            )
        )

    for sample in samples:
        if is_wrong_way(sample):
            segment.append(sample)
            continue
        flush()
        segment = []
    flush()
    return events


def detect_harsh_brake_events(
    track_samples: list[TrackSample],
    brake_threshold_kmh: float = 20.0,
    window_sec: float = 1.0,
) -> list[GeneratedEvent]:
    samples = sorted(track_samples, key=lambda sample: sample.timestamp)
    events: list[GeneratedEvent] = []
    left = 0

    for right, current in enumerate(samples):
        while (
            current.timestamp - samples[left].timestamp
        ).total_seconds() > window_sec and left < right:
            left += 1
        before = samples[left]
        delta = before.speed_kmh - current.speed_kmh
        if delta > brake_threshold_kmh:
            events.append(
                GeneratedEvent(
                    track_id=current.track_id,
                    camera_id=current.camera_id,
                    event_type="harsh_brake",
                    time_start=current.timestamp,
                    time_end=current.timestamp,
                    lat=current.lat,
                    lon=current.lon,
                    lane_number=current.lane_number,
                    vehicle_type=current.vehicle_type,
                    details={
                        "speed_before": before.speed_kmh,
                        "speed_after": current.speed_kmh,
                        "delta_speed_kmh": delta,
                    },
                )
            )
    return events


def detect_congestion_events(
    all_samples: Iterable[TrackSample],
    speed_threshold_kmh: float = 15.0,
    min_vehicle_count: int = 3,
    window_sec: int = 60,
) -> list[GeneratedEvent]:
    buckets: dict[tuple[str, int | None, datetime], list[TrackSample]] = defaultdict(list)
    for sample in all_samples:
        bucket_time = sample.timestamp.replace(second=0, microsecond=0)
        if window_sec != 60:
            seconds = int(sample.timestamp.timestamp())
            bucket_time = datetime.fromtimestamp(seconds - seconds % window_sec)
        buckets[(sample.camera_id, sample.lane_number, bucket_time)].append(sample)

    events: list[GeneratedEvent] = []
    for (camera_id, lane_number, bucket_time), samples in buckets.items():
        track_count = len({sample.track_id for sample in samples})
        avg_speed = sum(sample.speed_kmh for sample in samples) / len(samples)
        if track_count < min_vehicle_count or avg_speed >= speed_threshold_kmh:
            continue
        events.append(
            GeneratedEvent(
                track_id=None,
                camera_id=camera_id,
                event_type="congestion",
                time_start=bucket_time,
                time_end=bucket_time + timedelta(seconds=window_sec),
                lat=sum(sample.lat for sample in samples) / len(samples),
                lon=sum(sample.lon for sample in samples) / len(samples),
                lane_number=lane_number,
                vehicle_type=None,
                details={"avg_speed_kmh": avg_speed, "vehicle_count": track_count},
            )
        )
    return events


def _stable_lane(values: list[int | None]) -> int | None:
    first = values[0]
    if first is None:
        return None
    return first if all(value == first for value in values) else None


def _heading_in_range(value: float, start: float, end: float) -> bool:
    normalized_value = value % 360.0
    normalized_start = start % 360.0
    normalized_end = end % 360.0
    if normalized_start <= normalized_end:
        return normalized_start <= normalized_value <= normalized_end
    return normalized_value >= normalized_start or normalized_value <= normalized_end
