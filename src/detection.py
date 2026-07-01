from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Callable, Iterable, Protocol

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


UVH26_CLASS_NAMES: dict[int, str] = {
    0: "auto_rickshaw",
    1: "bicycle",
    2: "bus",
    3: "car",
    4: "cart",
    5: "construction_vehicle",
    6: "emergency_vehicle",
    7: "lcv",
    8: "motorcycle",
    9: "person",
    10: "tractor",
    11: "truck",
    12: "two_wheeler",
    13: "van",
}

DEFAULT_VEHICLE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "auto_rickshaw",
        "bicycle",
        "bus",
        "car",
        "cart",
        "construction_vehicle",
        "emergency_vehicle",
        "lcv",
        "motorcycle",
        "tractor",
        "truck",
        "two_wheeler",
        "van",
    }
)

DEFAULT_MODEL_PATH = os.getenv(
    "UVH26_YOLO_MODEL",
    "models/UVH-26-MV-YOLOv11-S.pt",
)


@dataclass(frozen=True)
class Detection:
    bbox: list[float]
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True)
class TrackedDetection:
    track_id: int
    bbox: list[float]
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True)
class FrameDetections:
    frame_index: int
    timestamp_sec: float
    detections: list[TrackedDetection]
    frame: np.ndarray | None = None


class FrameDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]:
        ...


class YOLOUVH26Detector:
    """YOLO detector wrapper for UVH-26 fine-tuned weights.

    The model path can be a local `.pt` file or any identifier accepted by
    `ultralytics.YOLO`. Keep the default configurable with UVH26_YOLO_MODEL so
    production deployments can point at downloaded Hugging Face weights without
    changing code.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        confidence_threshold: float = 0.25,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.model_path = str(model_path or DEFAULT_MODEL_PATH)
        self.confidence_threshold = confidence_threshold
        self.class_names = class_names or UVH26_CLASS_NAMES

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for YOLOUVH26Detector. "
                "Install requirements.txt or pass a custom FrameDetector."
            ) from exc

        self.model = YOLO(self.model_path)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None:
            return []

        detections: list[Detection] = []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        model_names = getattr(results[0], "names", {}) or {}
        for bbox, conf, class_id in zip(xyxy, confs, class_ids):
            class_name = self.class_names.get(
                int(class_id),
                str(model_names.get(int(class_id), f"class_{class_id}")),
            )
            detections.append(
                Detection(
                    bbox=[float(v) for v in bbox],
                    confidence=float(conf),
                    class_id=int(class_id),
                    class_name=class_name,
                )
            )
        return detections


@dataclass
class _Track:
    track_id: int
    bbox: np.ndarray
    class_id: int
    class_name: str
    confidence: float
    missed_frames: int = 0


class IOUTracker:
    """Small IOU tracker for Phase 1 stable IDs.

    It is intentionally dependency-light. ByteTrack can replace this class later
    without changing the process_video output contract.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 10,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_track_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(self, detections: list[Detection]) -> list[TrackedDetection]:
        if not detections:
            self._age_unmatched_tracks(set())
            return []

        detection_boxes = [np.array(det.bbox, dtype=np.float32) for det in detections]
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        assignments: list[tuple[int, int]] = []

        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for det_idx, det_box in enumerate(detection_boxes):
                candidates.append((_iou(track.bbox, det_box), track_id, det_idx))

        for score, track_id, det_idx in sorted(candidates, reverse=True):
            if score < self.iou_threshold:
                break
            if track_id in matched_tracks or det_idx in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections.add(det_idx)
            assignments.append((track_id, det_idx))

        for track_id, det_idx in assignments:
            detection = detections[det_idx]
            self._tracks[track_id] = _Track(
                track_id=track_id,
                bbox=detection_boxes[det_idx],
                class_id=detection.class_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
                missed_frames=0,
            )

        self._age_unmatched_tracks(matched_tracks)

        for det_idx, detection in enumerate(detections):
            if det_idx in matched_detections:
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = _Track(
                track_id=track_id,
                bbox=detection_boxes[det_idx],
                class_id=detection.class_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
            )
            assignments.append((track_id, det_idx))

        assignment_by_detection = {det_idx: track_id for track_id, det_idx in assignments}
        return [
            TrackedDetection(
                track_id=assignment_by_detection[det_idx],
                bbox=detection.bbox,
                confidence=detection.confidence,
                class_id=detection.class_id,
                class_name=detection.class_name,
            )
            for det_idx, detection in enumerate(detections)
        ]

    def _age_unmatched_tracks(self, matched_tracks: set[int]) -> None:
        expired: list[int] = []
        for track_id, track in self._tracks.items():
            if track_id in matched_tracks:
                continue
            track.missed_frames += 1
            if track.missed_frames > self.max_missed_frames:
                expired.append(track_id)
        for track_id in expired:
            del self._tracks[track_id]


def process_video(
    video_path: str,
    detector: FrameDetector | None = None,
    tracker: IOUTracker | None = None,
    model_path: str | os.PathLike[str] | None = None,
    confidence_threshold: float = 0.25,
    allowed_class_names: set[str] | frozenset[str] | None = DEFAULT_VEHICLE_CLASS_NAMES,
    roi_contains_center: Callable[[float, float], bool] | None = None,
) -> Iterable[FrameDetections]:
    """Yield per-frame detections with stable track IDs."""

    if not _is_stream_source(video_path):
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path}")

    active_detector = detector or YOLOUVH26Detector(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
    )
    active_tracker = tracker or IOUTracker()

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise RuntimeError(f"Could not open video source: {video_path}")

    fps = video.get(cv2.CAP_PROP_FPS) or 0.0
    frame_index = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break

            detections = _filter_detections(
                active_detector.detect(frame),
                allowed_class_names=allowed_class_names,
                roi_contains_center=roi_contains_center,
            )
            tracked = active_tracker.update(detections)
            timestamp_sec = frame_index / fps if fps > 0 else 0.0
            yield FrameDetections(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                detections=tracked,
                frame=frame,
            )
            frame_index += 1
    finally:
        video.release()


def _filter_detections(
    detections: list[Detection],
    allowed_class_names: set[str] | frozenset[str] | None,
    roi_contains_center: Callable[[float, float], bool] | None,
) -> list[Detection]:
    filtered: list[Detection] = []
    for detection in detections:
        if allowed_class_names is not None and detection.class_name not in allowed_class_names:
            continue
        if roi_contains_center is not None:
            x1, y1, x2, y2 = detection.bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if not roi_contains_center(cx, cy):
                continue
        filtered.append(detection)
    return filtered


def _is_stream_source(source: str) -> bool:
    lowered = source.lower()
    return lowered.startswith(("rtsp://", "http://", "https://", "tcp://", "udp://"))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))

    intersection_w = max(0.0, x2 - x1)
    intersection_h = max(0.0, y2 - y1)
    intersection = intersection_w * intersection_h
    if intersection <= 0:
        return 0.0

    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0
