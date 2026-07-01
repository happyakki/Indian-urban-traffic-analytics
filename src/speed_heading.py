from __future__ import annotations

import math
from statistics import mean
from typing import Sequence

EARTH_RADIUS_M = 6_371_000.0


def haversine_distance_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def speed_kmh_from_points(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    dt_sec: float,
) -> float:
    if dt_sec <= 0:
        return 0.0
    return haversine_distance_m(lat1, lon1, lat2, lon2) / dt_sec * 3.6


def heading_deg_from_points(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)

    y = math.sin(d_lambda) * math.cos(phi2)
    x = (
        math.cos(phi1) * math.sin(phi2)
        - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    )
    return normalize_heading_deg(math.degrees(math.atan2(y, x)))


def normalize_heading_deg(value: float) -> float:
    normalized = (value + 180.0) % 360.0 - 180.0
    return 180.0 if normalized == -180.0 else normalized


def moving_average(values: Sequence[float], window_size: int = 3) -> list[float]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if not values:
        return []

    averaged: list[float] = []
    for idx in range(len(values)):
        start = max(0, idx - window_size + 1)
        averaged.append(float(mean(values[start : idx + 1])))
    return averaged
