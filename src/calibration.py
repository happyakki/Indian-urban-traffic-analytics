from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class LaneConfig:
    lane_number: int
    polygon: list[tuple[float, float]]
    allowed_heading: tuple[float, float] | None = None
    speed_limit_kmh: float | None = None


@dataclass(frozen=True)
class CalibrationConfig:
    camera_id: str
    image_points: np.ndarray
    gps_points: np.ndarray
    lanes: list[LaneConfig]


class ViewTransformer:
    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        if source.shape != (4, 2) or target.shape != (4, 2):
            raise ValueError("source and target must both be 4x2 arrays")

        self.source = source.astype(np.float32)
        self.target = target.astype(np.float32)
        self.m = cv2.getPerspectiveTransform(self.source, self.target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must be an Nx2 array")

        reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)
        transformed_points = cv2.perspectiveTransform(reshaped_points, self.m)
        return transformed_points.reshape(-1, 2)

    def contains_image_point(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.source, (float(x), float(y)), False) >= 0


def load_calibration_config(path: str | Path, source_id: str | None = None) -> CalibrationConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)
    payload = _select_payload(payload, source_id)

    lanes = [
        LaneConfig(
            lane_number=int(lane["lane_number"]),
            polygon=[(float(lat), float(lon)) for lat, lon in lane["polygon"]],
            allowed_heading=(
                tuple(float(v) for v in lane["allowed_heading"])
                if lane.get("allowed_heading") is not None
                else None
            ),
            speed_limit_kmh=(
                float(lane["speed_limit_kmh"])
                if lane.get("speed_limit_kmh") is not None
                else None
            ),
        )
        for lane in payload.get("lanes", [])
    ]

    return CalibrationConfig(
        camera_id=str(payload["camera_id"]),
        image_points=np.array(payload["image_points"], dtype=np.float32),
        gps_points=np.array(payload["gps_points"], dtype=np.float32),
        lanes=lanes,
    )


def transformer_from_config(config: CalibrationConfig) -> ViewTransformer:
    return ViewTransformer(config.image_points, config.gps_points)


def update_image_points_in_config(
    path: str | Path,
    image_points: list[tuple[float, float]],
) -> None:
    update_calibration_points_in_config(path, image_points=image_points)


def update_calibration_points_in_config(
    path: str | Path,
    image_points: list[tuple[float, float]] | None = None,
    gps_points: list[tuple[float, float]] | None = None,
    source_id: str | None = None,
) -> None:
    if image_points is not None and len(image_points) != 4:
        raise ValueError("image_points must contain exactly 4 points")
    if gps_points is not None and len(gps_points) != 4:
        raise ValueError("gps_points must contain exactly 4 points")

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if source_id is not None:
        payload = _ensure_multi_source_payload(payload, source_id)
        target_payload = payload["sources"][source_id]
        target_payload["camera_id"] = source_id
    else:
        target_payload = payload

    if image_points is not None:
        target_payload["image_points"] = [
            [round(float(x), 3), round(float(y), 3)] for x, y in image_points
        ]
    if gps_points is not None:
        target_payload["gps_points"] = [
            [float(lat), float(lon)] for lat, lon in gps_points
        ]

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")


def has_calibration_source(path: str | Path, source_id: str) -> bool:
    config_path = Path(path)
    if not config_path.exists():
        return False
    with config_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if "sources" in payload:
        return source_id in payload["sources"]
    return payload.get("camera_id") == source_id


def ensure_calibration_source(path: str | Path, source_id: str) -> None:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    payload = _ensure_multi_source_payload(payload, source_id)
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")


def _select_payload(payload: dict, source_id: str | None) -> dict:
    if "sources" not in payload:
        return payload
    sources = payload["sources"]
    if source_id is None:
        if len(sources) == 1:
            return next(iter(sources.values()))
        raise ValueError("source_id is required when config contains multiple sources")
    if source_id not in sources:
        raise KeyError(f"No calibration found for source '{source_id}'")
    return sources[source_id]


def _ensure_multi_source_payload(payload: dict, source_id: str) -> dict:
    if "sources" in payload:
        sources = payload["sources"]
    else:
        legacy_id = str(payload.get("camera_id", "default"))
        sources = {legacy_id: payload}
        payload = {"sources": sources}

    if source_id not in sources:
        sources[source_id] = {
            "camera_id": source_id,
            "image_points": [],
            "gps_points": [],
            "lanes": [],
        }
    return payload
