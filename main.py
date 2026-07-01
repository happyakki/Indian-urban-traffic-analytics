from __future__ import annotations

import argparse
import logging
from pathlib import Path
import shutil

import cv2
import numpy as np

from src.calibration import (
    CalibrationConfig,
    ViewTransformer,
    ensure_calibration_source,
    has_calibration_source,
    load_calibration_config,
    transformer_from_config,
    update_calibration_points_in_config,
)
from src.detection import DEFAULT_MODEL_PATH, TrackedDetection, process_video
from src.roi_editor import edit_roi_image_points
from src.speed_heading import heading_deg_from_points, speed_kmh_from_points


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run traffic video processing with optional ROI calibration editing."
    )
    parser.add_argument("input_source", help="Path to a video file or an RTSP/HTTP stream URL.")
    parser.add_argument(
        "--config",
        default=None,
        help="Calibration JSON file. If provided, you can update image_points before processing.",
    )
    parser.add_argument(
        "--roi-only",
        action="store_true",
        help="Open the ROI editor and exit without loading the detection model.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "UVH-26 YOLOv11 model path or Hugging Face/local identifier. "
            "If omitted, detection.py uses the configured default."
        ),
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detection threshold.")
    parser.add_argument(
        "--output-dir",
        default="output_video",
        help="Directory where the annotated output video will be saved.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not show the live annotated frame preview while processing.",
    )
    args = parser.parse_args()

    input_source = str(args.input_source)
    source_id = _source_id(input_source)
    if not _is_stream_source(input_source) and not Path(input_source).exists():
        raise FileNotFoundError(f"Video not found: {input_source}")

    calibration: CalibrationConfig | None = None
    if args.config:
        config_path = _ensure_calibration_config(Path(args.config))
        _maybe_update_calibration(input_source, config_path, source_id)
        calibration = load_calibration_config(config_path, source_id=source_id)
    elif args.roi_only:
        raise ValueError("--roi-only requires --config so updated image_points can be saved.")

    if args.roi_only:
        return
    if calibration is None:
        raise ValueError("--config is required so ROI and GPS calibration are available.")

    configure_logging()
    annotator: VideoAnnotator | None = None
    try:
        transformer = transformer_from_config(calibration)
        annotator = VideoAnnotator(
            input_source,
            Path(args.output_dir),
            calibration,
            show_preview=not args.no_preview,
        )
        for frame_result in process_video(
            input_source,
            model_path=args.model,
            confidence_threshold=args.conf,
            roi_contains_center=transformer.contains_image_point,
        ):
            should_continue = annotator.write(
                frame_result.frame,
                frame_result.detections,
                frame_result.timestamp_sec,
            )
            if not should_continue:
                print("Stopped preview/output processing by user request.")
                break
            logging.info(
                "frame=%s time=%.3fs detections=%s",
                frame_result.frame_index,
                frame_result.timestamp_sec,
                len(frame_result.detections),
            )
        print(f"Annotated video saved to {annotator.output_path}")
    except FileNotFoundError as exc:
        model_path = args.model or DEFAULT_MODEL_PATH
        raise FileNotFoundError(
            f"Detection model not found: {model_path}. Pass --model path\\to\\weights.pt, "
            "set UVH26_YOLO_MODEL, or use --roi-only when you only want to edit ROI."
        ) from exc
    finally:
        if annotator is not None:
            annotator.close()


class VideoAnnotator:
    def __init__(
        self,
        input_source: str,
        output_dir: Path,
        calibration: CalibrationConfig | None,
        show_preview: bool = True,
    ) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / f"{_output_stem(input_source)}_annotated.mp4"
        self.writer: cv2.VideoWriter | None = None
        self.fps = _read_video_fps(input_source)
        self.show_preview = show_preview
        self.preview_window_name = "Traffic Analytics Output"
        self.transformer: ViewTransformer | None = (
            transformer_from_config(calibration) if calibration else None
        )
        self.roi_points = (
            calibration.image_points.astype(np.int32) if calibration is not None else None
        )
        self.previous_positions: dict[int, tuple[float, float, float]] = {}
        self.latest_motion: dict[int, tuple[float | None, float | None]] = {}

    def write(
        self,
        frame: np.ndarray | None,
        detections: list[TrackedDetection],
        timestamp_sec: float,
    ) -> bool:
        if frame is None:
            return True
        output = frame.copy()
        self._ensure_writer(output)
        self._draw_roi(output)
        for detection in detections:
            speed_kmh, heading_deg = self._estimate_motion(detection, timestamp_sec)
            self._draw_detection(output, detection, speed_kmh, heading_deg)
        if self.writer is not None:
            self.writer.write(output)
        return self._show_preview(output)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.show_preview:
            cv2.destroyWindow(self.preview_window_name)

    def _ensure_writer(self, frame: np.ndarray) -> None:
        if self.writer is not None:
            return
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            self.fps,
            (width, height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not create output video: {self.output_path}")

    def _estimate_motion(
        self,
        detection: TrackedDetection,
        timestamp_sec: float,
    ) -> tuple[float | None, float | None]:
        if self.transformer is None:
            return None, None

        x1, y1, x2, y2 = detection.bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if not self.transformer.contains_image_point(cx, cy):
            return None, None

        latlon = self.transformer.transform_points(
            np.array([[cx, cy]], dtype=np.float32)
        )[0]
        lat = float(latlon[0])
        lon = float(latlon[1])

        previous = self.previous_positions.get(detection.track_id)
        self.previous_positions[detection.track_id] = (timestamp_sec, lat, lon)
        if previous is None:
            self.latest_motion[detection.track_id] = (None, None)
            return None, None

        previous_time, previous_lat, previous_lon = previous
        dt_sec = timestamp_sec - previous_time
        speed_kmh = speed_kmh_from_points(previous_lat, previous_lon, lat, lon, dt_sec)
        heading_deg = heading_deg_from_points(previous_lat, previous_lon, lat, lon)
        self.latest_motion[detection.track_id] = (speed_kmh, heading_deg)
        return speed_kmh, heading_deg

    def _draw_detection(
        self,
        frame: np.ndarray,
        detection: TrackedDetection,
        speed_kmh: float | None,
        heading_deg: float | None,
    ) -> None:
        x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox]
        color = _color_for_class(detection.class_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        speed_text = f"{speed_kmh:.1f} km/h" if speed_kmh is not None else "n/a"
        heading_text = f"{heading_deg:.0f} deg" if heading_deg is not None else "n/a"
        label = (
            f"ID {detection.track_id} {detection.class_name} "
            f"{detection.confidence:.2f} | {speed_text} | {heading_text}"
        )
        _draw_label(frame, label, x1, max(0, y1 - 8), color)

    def _draw_roi(self, frame: np.ndarray) -> None:
        if self.roi_points is None or len(self.roi_points) != 4:
            return
        points = self.roi_points.reshape((-1, 1, 2))
        overlay = frame.copy()
        cv2.fillPoly(overlay, [points], (40, 180, 255))
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0.0, frame)
        cv2.polylines(frame, [points], True, (0, 220, 255), 3)
        first = tuple(int(v) for v in self.roi_points[0])
        _draw_label(frame, "ROI", first[0], max(0, first[1] - 8), (0, 220, 255))

    def _show_preview(self, frame: np.ndarray) -> bool:
        if not self.show_preview:
            return True
        cv2.imshow(self.preview_window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        return key not in (ord("q"), 27)


def _read_video_fps(input_source: str) -> float:
    video = cv2.VideoCapture(str(input_source))
    try:
        fps = video.get(cv2.CAP_PROP_FPS) or 0.0
        return fps if fps > 0 else 25.0
    finally:
        video.release()


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    palette = (
        (60, 180, 255),
        (80, 220, 120),
        (255, 170, 60),
        (210, 90, 255),
        (255, 90, 90),
        (90, 210, 255),
        (170, 255, 80),
        (255, 220, 80),
        (190, 140, 255),
        (120, 120, 255),
        (80, 255, 210),
        (220, 220, 220),
        (130, 200, 80),
        (255, 130, 180),
    )
    return palette[class_id % len(palette)]


def _draw_label(
    frame: np.ndarray,
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    y = max(text_height + baseline + 4, y)
    x2 = min(frame.shape[1] - 1, x + text_width + 8)
    y1 = max(0, y - text_height - baseline - 6)
    cv2.rectangle(frame, (x, y1), (x2, y + 4), color, -1)
    cv2.putText(frame, label, (x + 4, y - 4), font, scale, (20, 20, 20), thickness, cv2.LINE_AA)


def _is_stream_source(source: str) -> bool:
    lowered = source.lower()
    return lowered.startswith(("rtsp://", "http://", "https://", "tcp://", "udp://"))


def _output_stem(input_source: str) -> str:
    if _is_stream_source(input_source):
        return "stream"
    return Path(input_source).stem


def _source_id(input_source: str) -> str:
    if _is_stream_source(input_source):
        cleaned = input_source.split("://", 1)[1].split("/", 1)[0]
        return "".join(char if char.isalnum() else "_" for char in cleaned).strip("_") or "stream"
    return Path(input_source).stem


def _ensure_calibration_config(config_path: Path) -> Path:
    if config_path.exists():
        return config_path

    example_path = config_path.with_name(
        f"{config_path.stem}.example{config_path.suffix}"
    )
    if example_path.exists():
        config_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(example_path, config_path)
        print(f"Created {config_path} from {example_path}")
        return config_path

    raise FileNotFoundError(
        f"Calibration config not found: {config_path}. "
        f"Create it or pass the example file directly: {example_path}"
    )


def _maybe_update_calibration(input_source: str, config_path: Path, source_id: str) -> None:
    is_new_source = not has_calibration_source(config_path, source_id)
    ensure_calibration_source(config_path, source_id)
    calibration = load_calibration_config(config_path, source_id=source_id)
    current_points = [] if is_new_source else [(float(x), float(y)) for x, y in calibration.image_points]
    current_gps_points = (
        None
        if is_new_source
        else [(float(lat), float(lon)) for lat, lon in calibration.gps_points]
    )
    if is_new_source:
        print(f"No calibration found for source '{source_id}'. Opening ROI/GPS editor.")
    else:
        answer = input(
            f"Calibration config has ROI and GPS points for source '{source_id}'. "
            "Do you want to draw/update them? [y/N]: "
        ).strip().lower()
        if answer not in {"y", "yes"}:
            return

    edit_result = edit_roi_image_points(input_source, current_points, current_gps_points)
    if edit_result is None:
        print("ROI edit cancelled; config unchanged.")
        if is_new_source:
            raise ValueError(
                f"Calibration is required before detection for new source '{source_id}'."
            )
        return

    update_calibration_points_in_config(
        config_path,
        image_points=edit_result.image_points,
        gps_points=edit_result.gps_points,
        source_id=source_id,
    )
    print(f"Updated ROI and GPS calibration for source '{source_id}' in {config_path}")


if __name__ == "__main__":
    main()
