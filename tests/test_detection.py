from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.detection import Detection, IOUTracker, process_video


class FakeDetector:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        offset = self.calls - 1
        return [
            Detection(
                bbox=[10 + offset, 10, 30 + offset, 30],
                confidence=0.9,
                class_id=3,
                class_name="car",
            )
        ]


def test_iou_tracker_keeps_id_for_overlapping_detections() -> None:
    tracker = IOUTracker(iou_threshold=0.2)

    first = tracker.update(
        [Detection([10, 10, 30, 30], 0.9, 3, "car")]
    )
    second = tracker.update(
        [Detection([12, 10, 32, 30], 0.8, 3, "car")]
    )

    assert first[0].track_id == second[0].track_id
    assert second[0].class_name == "car"


def test_process_video_yields_tracked_frame_detections(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (64, 64),
    )
    for _ in range(2):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    frames = list(process_video(str(video_path), detector=FakeDetector()))

    assert [frame.frame_index for frame in frames] == [0, 1]
    assert frames[0].timestamp_sec == 0.0
    assert frames[1].timestamp_sec == 0.1
    assert frames[0].detections[0].track_id == frames[1].detections[0].track_id
