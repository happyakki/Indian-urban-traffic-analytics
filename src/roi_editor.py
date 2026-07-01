from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


WINDOW_NAME = "Traffic ROI Editor"
PANEL_WIDTH = 430
POINT_RADIUS = 5


@dataclass(frozen=True)
class Button:
    key: str
    label: str
    rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class TextField:
    point_index: int
    kind: str
    rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class ROIEditResult:
    image_points: list[tuple[float, float]]
    gps_points: list[tuple[float, float]]


class ROIEditor:
    """OpenCV UI for ordered quadrilateral ROI editing."""

    def __init__(
        self,
        video_path: str | Path,
        initial_points: list[tuple[float, float]] | None = None,
        initial_gps_points: list[tuple[float, float]] | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.points = list(initial_points or [])
        self.mode = "direct"
        self.intersection_points: list[tuple[float, float]] = []
        self.frame_index = 0
        self.saved = False
        self.cancelled = False
        self.buttons: list[Button] = []
        if initial_gps_points is None:
            self.gps_values = [["", ""] for _ in range(4)]
        else:
            self.gps_values = [
                [str(float(lat)), str(float(lon))] for lat, lon in initial_gps_points[:4]
            ]
            while len(self.gps_values) < 4:
                self.gps_values.append(["", ""])
        self.text_fields: list[TextField] = []
        self.active_field: tuple[int, str] | None = None

        self.video = cv2.VideoCapture(str(self.video_path))
        if not self.video.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")

        self.frame_count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        self.frame_count = max(self.frame_count, 1)
        self.current_frame = self._read_frame(0)

    def run(self) -> ROIEditResult | None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)
        if self.frame_count > 1:
            cv2.createTrackbar("Frame", WINDOW_NAME, 0, self.frame_count - 1, self._on_frame)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        try:
            while True:
                cv2.imshow(WINDOW_NAME, self._render())
                key = cv2.waitKey(30) & 0xFF
                if self._handle_text_key(key):
                    continue
                if key in (ord("q"), 27):
                    self.cancelled = True
                    break
                if key == ord("d"):
                    self._set_direct_mode()
                elif key == ord("i"):
                    self._set_intersection_mode()
                elif key == ord("u"):
                    self._undo()
                elif key == ord("c"):
                    self._clear()
                elif key == ord("s"):
                    self._save()

                if self.saved or self.cancelled:
                    break
        finally:
            self.video.release()
            cv2.destroyWindow(WINDOW_NAME)

        if not self.saved:
            return None
        return ROIEditResult(self.points, self._gps_points())

    def _on_frame(self, frame_index: int) -> None:
        self.frame_index = int(frame_index)
        self.current_frame = self._read_frame(self.frame_index)

    def _read_frame(self, frame_index: int) -> np.ndarray:
        self.video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.video.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_index}")
        return frame

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        frame_width = self.current_frame.shape[1]
        if x >= frame_width:
            self._handle_panel_click(x, y)
            return

        if len(self.points) >= 4:
            return

        point = (float(x), float(y))
        if self.mode == "direct":
            self.points.append(point)
            return

        self.intersection_points.append(point)
        if len(self.intersection_points) == 4:
            intersection = _line_intersection(*self.intersection_points)
            self.intersection_points = []
            if intersection is not None:
                self.points.append(intersection)

    def _handle_panel_click(self, x: int, y: int) -> None:
        for field in self.text_fields:
            x1, y1, x2, y2 = field.rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.active_field = (field.point_index, field.kind)
                return

        for button in self.buttons:
            x1, y1, x2, y2 = button.rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                if button.key == "direct":
                    self._set_direct_mode()
                elif button.key == "intersect":
                    self._set_intersection_mode()
                elif button.key == "undo":
                    self._undo()
                elif button.key == "clear":
                    self._clear()
                elif button.key == "save":
                    self._save()
                elif button.key == "cancel":
                    self.cancelled = True
                return

    def _set_direct_mode(self) -> None:
        self.mode = "direct"
        self.intersection_points = []
        self.active_field = None

    def _set_intersection_mode(self) -> None:
        self.mode = "intersect"
        self.intersection_points = []
        self.active_field = None

    def _undo(self) -> None:
        if self.intersection_points:
            self.intersection_points.pop()
        elif self.points:
            self.points.pop()

    def _clear(self) -> None:
        self.points = []
        self.intersection_points = []

    def _save(self) -> None:
        if len(self.points) == 4 and self._gps_points_valid():
            self.saved = True

    def _render(self) -> np.ndarray:
        frame = self.current_frame.copy()
        self._draw_points(frame)
        return np.hstack([frame, self._render_panel(frame.shape[0])])

    def _draw_points(self, frame: np.ndarray) -> None:
        ordered = [(int(x), int(y)) for x, y in self.points]
        for idx, point in enumerate(ordered):
            cv2.circle(frame, point, POINT_RADIUS, (0, 255, 255), -1)
            cv2.putText(
                frame,
                f"P{idx + 1}",
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        if len(ordered) > 1:
            cv2.polylines(frame, [np.array(ordered, dtype=np.int32)], False, (0, 255, 0), 2)
        if len(ordered) == 4:
            cv2.polylines(frame, [np.array(ordered, dtype=np.int32)], True, (0, 255, 0), 2)

        helper = [(int(x), int(y)) for x, y in self.intersection_points]
        for idx, point in enumerate(helper):
            cv2.circle(frame, point, POINT_RADIUS, (255, 200, 0), -1)
            cv2.putText(
                frame,
                f"L{idx + 1}",
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                2,
            )
        if len(helper) >= 2:
            cv2.line(frame, helper[0], helper[1], (255, 200, 0), 1)
        if len(helper) == 4:
            cv2.line(frame, helper[2], helper[3], (255, 200, 0), 1)

    def _render_panel(self, height: int) -> np.ndarray:
        panel = np.full((height, PANEL_WIDTH, 3), 34, dtype=np.uint8)
        x = 18
        y = 34
        self.buttons = []
        self.text_fields = []

        self._text(panel, "ROI Editor", x, y, 0.85, (245, 245, 245), 2)
        y += 38
        self._text(panel, f"Frame: {self.frame_index + 1}/{self.frame_count}", x, y)
        y += 28
        self._text(panel, f"Mode: {self.mode}", x, y)
        y += 28
        self._text(panel, f"Next point: P{min(len(self.points) + 1, 4)}", x, y)
        y += 28

        self._draw_wrapped(panel, "Choose ROI points in road-boundary order. Save is enabled only after P1-P4.", x, y)
        y += 86

        y = self._button(panel, "direct", "Direct point (D)", y, active=self.mode == "direct")
        y = self._button(panel, "intersect", "Intersect (I)", y, active=self.mode == "intersect")
        y = self._button(panel, "undo", "Undo (U)", y)
        y = self._button(panel, "clear", "Clear (C)", y)
        y = self._button(panel, "save", "Save (S)", y, enabled=len(self.points) == 4 and self._gps_points_valid())
        y = self._button(panel, "cancel", "Cancel (Q/Esc)", y)

        y += 16
        self._text(panel, "GPS coordinates", x, y, 0.58, (245, 245, 245), 1)
        y += 26
        y = self._draw_gps_fields(panel, y)
        y += 12
        if self.mode == "intersect":
            needed = 4 - len(self.intersection_points)
            self._draw_wrapped(panel, f"Intersect mode: click 2 points on line A, then 2 on line B. {needed} clicks left.", x, y)
        else:
            self._draw_wrapped(panel, "Direct mode: each frame click adds the next ROI corner.", x, y)
        return panel

    def _button(
        self,
        panel: np.ndarray,
        key: str,
        label: str,
        y: int,
        active: bool = False,
        enabled: bool = True,
    ) -> int:
        x1, x2 = 18, PANEL_WIDTH - 18
        y1, y2 = y, y + 34
        fill = (72, 118, 78) if active else (68, 68, 68)
        text = (245, 245, 245) if enabled else (140, 140, 140)
        cv2.rectangle(panel, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(panel, (x1, y1), (x2, y2), (115, 115, 115), 1)
        self._text(panel, label, x1 + 12, y1 + 23, 0.52, text, 1)
        if enabled:
            self.buttons.append(Button(key, label, (self.current_frame.shape[1] + x1, y1, self.current_frame.shape[1] + x2, y2)))
        return y + 44

    def _draw_wrapped(self, panel: np.ndarray, text: str, x: int, y: int) -> None:
        line = ""
        for word in text.split():
            candidate = f"{line} {word}".strip()
            if len(candidate) > 42:
                self._text(panel, line, x, y, 0.48, (220, 220, 220), 1)
                y += 22
                line = word
            else:
                line = candidate
        if line:
            self._text(panel, line, x, y, 0.48, (220, 220, 220), 1)

    def _draw_gps_fields(self, panel: np.ndarray, y: int) -> int:
        left = 18
        lat_x = 86
        lon_x = 248
        box_w = 150
        box_h = 30
        self._text(panel, "Point", left, y + 20, 0.48, (220, 220, 220), 1)
        self._text(panel, "Latitude", lat_x, y + 20, 0.48, (220, 220, 220), 1)
        self._text(panel, "Longitude", lon_x, y + 20, 0.48, (220, 220, 220), 1)
        y += 28
        for idx in range(4):
            self._text(panel, f"P{idx + 1}", left, y + 21, 0.52, (245, 245, 245), 1)
            self._draw_text_field(panel, idx, "lat", lat_x, y, box_w, box_h)
            self._draw_text_field(panel, idx, "lon", lon_x, y, box_w, box_h)
            y += 38
        return y

    def _draw_text_field(
        self,
        panel: np.ndarray,
        point_index: int,
        kind: str,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> None:
        active = self.active_field == (point_index, kind)
        value = self.gps_values[point_index][0 if kind == "lat" else 1]
        valid = _is_float(value)
        fill = (58, 68, 82) if active else (48, 48, 48)
        border = (80, 210, 255) if active else ((90, 160, 90) if valid else (90, 90, 220))
        cv2.rectangle(panel, (x, y), (x + width, y + height), fill, -1)
        cv2.rectangle(panel, (x, y), (x + width, y + height), border, 1)
        shown = value[-15:]
        self._text(panel, shown, x + 8, y + 21, 0.5, (245, 245, 245), 1)
        self.text_fields.append(
            TextField(
                point_index,
                kind,
                (self.current_frame.shape[1] + x, y, self.current_frame.shape[1] + x + width, y + height),
            )
        )

    def _handle_text_key(self, key: int) -> bool:
        if self.active_field is None or key == 255:
            return False
        point_index, kind = self.active_field
        value_index = 0 if kind == "lat" else 1
        if key in (13, 10):
            self.active_field = None
            return True
        if key in (8, 127):
            self.gps_values[point_index][value_index] = self.gps_values[point_index][value_index][:-1]
            return True
        char = chr(key) if 0 <= key < 128 else ""
        if char in "0123456789.-":
            self.gps_values[point_index][value_index] += char
            return True
        return key not in (ord("q"), 27, ord("d"), ord("i"), ord("u"), ord("c"), ord("s"))

    def _gps_points_valid(self) -> bool:
        return all(_is_float(value) for row in self.gps_values for value in row)

    def _gps_points(self) -> list[tuple[float, float]]:
        return [(float(lat), float(lon)) for lat, lon in self.gps_values]

    def _text(
        self,
        image: np.ndarray,
        text: str,
        x: int,
        y: int,
        scale: float = 0.52,
        color: tuple[int, int, int] = (225, 225, 225),
        thickness: int = 1,
    ) -> None:
        cv2.putText(
            image,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def edit_roi_image_points(
    video_path: str | Path,
    initial_points: list[tuple[float, float]] | None = None,
    initial_gps_points: list[tuple[float, float]] | None = None,
) -> ROIEditResult | None:
    return ROIEditor(video_path, initial_points, initial_gps_points).run()


def _line_intersection(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = a1
    x2, y2 = a2
    x3, y3 = b1
    x4, y4 = b2
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-9:
        return None

    px = (
        (x1 * y2 - y1 * x2) * (x3 - x4)
        - (x1 - x2) * (x3 * y4 - y3 * x4)
    ) / denominator
    py = (
        (x1 * y2 - y1 * x2) * (y3 - y4)
        - (y1 - y2) * (x3 * y4 - y3 * x4)
    ) / denominator
    return float(px), float(py)


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return bool(value.strip())
