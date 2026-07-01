from __future__ import annotations

from src.calibration import LaneConfig


def assign_lane(lat: float, lon: float, lanes: list[LaneConfig]) -> int | None:
    for lane in lanes:
        if _point_in_polygon(lat, lon, lane.polygon):
            return lane.lane_number
    return None


def _point_in_polygon(
    lat: float,
    lon: float,
    polygon: list[tuple[float, float]],
) -> bool:
    inside = False
    j = len(polygon) - 1
    for i, (lat_i, lon_i) in enumerate(polygon):
        lat_j, lon_j = polygon[j]
        intersects = (lon_i > lon) != (lon_j > lon) and (
            lat
            < (lat_j - lat_i) * (lon - lon_i) / (lon_j - lon_i + 1e-12) + lat_i
        )
        if intersects:
            inside = not inside
        j = i
    return inside
