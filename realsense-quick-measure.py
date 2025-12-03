#!/usr/bin/env python3
"""
Quick depth measuring utility for Intel RealSense cameras.

Launch with `conda activate rs-measure-gui && python realsense-quick-measure.py`.
Requires PyQt5, numpy, and pyrealsense2.
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover
    rs = None

try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
except Exception:  # pragma: no cover - matplotlib optional
    FigureCanvas = None
    Figure = None

# Shared styling for group boxes so every panel reads consistently.
GROUPBOX_STYLE = """
QGroupBox {
    font-size: 12px;
    font-weight: 600;
    margin-top: 10px;
    border: 1px solid #d8d8d8;
    border-radius: 6px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 6px;
    background-color: #fafafa;
}
"""


class RealSenseWorker(QtCore.QObject):
    """Background worker that streams depth frames from a RealSense device."""

    frameReady = QtCore.pyqtSignal(object)
    statusChanged = QtCore.pyqtSignal(str)
    errorOccurred = QtCore.pyqtSignal(str)
    cameraInfoAvailable = QtCore.pyqtSignal(dict)
    depthScaleChanged = QtCore.pyqtSignal(float)
    intrinsicsAvailable = QtCore.pyqtSignal(object)
    colorFrameReady = QtCore.pyqtSignal(object)

    def __init__(
        self,
        width: int = 848,
        height: int = 480,
        fps: int = 30,
        advanced_config_path: Optional[Path] = None,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._width = width
        self._height = height
        self._fps = fps
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._depth_scale: float = 0.001
        self._advanced_config_path = (
            advanced_config_path.expanduser().resolve() if advanced_config_path else None
        )
        self._preferred_profiles: list[Tuple[int, int, int]] = [
            # (1280, 720, 30),
            (1280, 720, 15),
            (848, 480, 30),
            (848, 480, 15),
            (640, 480, 30),
            (640, 480, 15),
        ]
        self._active_profile: Optional[Tuple[int, int, int]] = None
        self._profile_note: Optional[str] = None

    def start_stream(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        if rs is None:
            self.errorOccurred.emit("pyrealsense2 is not available in this environment.")
            return
        self._stop_event.clear()
        self.statusChanged.emit("Starting…")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        pipeline = None
        pipeline_started = False
        try:
            pipeline = rs.pipeline()
            (
                profile,
                self._active_profile,
                pipeline_started,
                start_note,
            ) = self._start_best_profile(pipeline)
            self._profile_note = None
            self._append_profile_note(start_note)

            depth_sensor = profile.get_device().first_depth_sensor()

            if depth_sensor:
                self._depth_scale = depth_sensor.get_depth_scale()
                self.depthScaleChanged.emit(self._depth_scale)
                self._apply_best_quality(depth_sensor)

            self._publish_intrinsics(profile)

            advanced_note = self._load_advanced_config(profile)
            self._append_profile_note(advanced_note)

            camera_info = self._collect_camera_info(profile, depth_sensor, self._profile_note)
            if camera_info:
                self.cameraInfoAvailable.emit(camera_info)

            self.statusChanged.emit("Streaming")

            while not self._stop_event.is_set():
                frames = pipeline.poll_for_frames()
                if not frames:
                    time.sleep(0.01)
                    continue

                depth_frame = frames.get_depth_frame()
                if not depth_frame:
                    continue

                depth_image = np.asanyarray(depth_frame.get_data()).copy()
                self.frameReady.emit(depth_image)

                color_frame = frames.get_color_frame()
                if color_frame:
                    color_image = np.asanyarray(color_frame.get_data()).copy()
                    self.colorFrameReady.emit(color_image)
        except Exception as exc:  # pragma: no cover
            self.errorOccurred.emit(str(exc))
        finally:
            if pipeline is not None and pipeline_started:
                pipeline.stop()
            self.statusChanged.emit("Stopped")

    def _apply_best_quality(self, depth_sensor: Optional["rs.sensor"]) -> None:
        """Attempt to enable higher-quality presets on the depth sensor."""
        if depth_sensor is None:
            return

        def set_option(option: "rs.option", value: float) -> None:
            if depth_sensor.supports(option):
                try:
                    depth_sensor.set_option(option, value)
                except Exception:
                    pass

        # Enable emitter if possible for more reliable depth, assuming indoor use.
        set_option(rs.option.emitter_enabled, 1.0)

        # Max laser power improves texture on many D400/L500 cameras.
        if depth_sensor.supports(rs.option.laser_power):
            maximum = depth_sensor.get_option_range(rs.option.laser_power).max
            set_option(rs.option.laser_power, maximum)

        # Use Intel's "High Accuracy" preset when available.
        if hasattr(rs, "rs400_visual_preset") and depth_sensor.supports(rs.option.visual_preset):
            try:
                set_option(rs.option.visual_preset, rs.rs400_visual_preset.high_accuracy)
            except Exception:
                pass

        # Allow the device to manage exposure automatically for changing scenes.
        set_option(rs.option.enable_auto_exposure, 1.0)

    def _collect_camera_info(
        self,
        profile: "rs.pipeline_profile",
        depth_sensor: Optional["rs.sensor"],
        profile_note: Optional[str],
    ) -> Dict[str, str]:
        """Gather metadata for display in the UI."""
        info: Dict[str, str] = {
            "Depth Scale (m)": f"{self._depth_scale:.6f}",
        }

        try:
            depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            info["Active Resolution"] = f"{depth_stream.width()}x{depth_stream.height()}"
            info["Active FPS"] = str(depth_stream.fps())
        except Exception:
            info["Active Resolution"] = f"{self._width}x{self._height}"
            info["Active FPS"] = str(self._fps)

        device = profile.get_device()
        if device:
            for field in (
                rs.camera_info.name,
                rs.camera_info.serial_number,
                rs.camera_info.firmware_version,
                rs.camera_info.product_line,
            ):
                if device.supports(field):
                    key = str(field).split(".")[-1].replace("_", " ").title()
                    info[key] = device.get_info(field)

        if depth_sensor:
            info["Sensor Type"] = depth_sensor.get_info(rs.camera_info.name)
            if depth_sensor.supports(rs.option.laser_power):
                info["Laser Power"] = f"{depth_sensor.get_option(rs.option.laser_power):.1f}"
            if depth_sensor.supports(rs.option.emitter_enabled):
                emitter = depth_sensor.get_option(rs.option.emitter_enabled)
                info["Emitter Enabled"] = "Yes" if emitter > 0 else "No"
            if depth_sensor.supports(rs.option.noise_filtering):
                info["Noise Filtering"] = f"{depth_sensor.get_option(rs.option.noise_filtering):.1f}"
            if depth_sensor.supports(rs.option.enable_auto_exposure):
                auto_exp = depth_sensor.get_option(rs.option.enable_auto_exposure)
                info["Auto Exposure"] = "On" if auto_exp > 0 else "Off"

        if profile_note:
            info["Profile Note"] = profile_note

        return info

    def _start_best_profile(
        self,
        pipeline: "rs.pipeline",
    ) -> Tuple["rs.pipeline_profile", Optional[Tuple[int, int, int]], bool, Optional[str]]:
        """Try preferred depth profiles before falling back to device default."""
        last_error: Optional[str] = None
        for width, height, fps in self._preferred_profiles:
            config = rs.config()
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            try:
                profile = pipeline.start(config)
                return profile, (width, height, fps), True, None
            except RuntimeError as exc:
                last_error = str(exc)
                continue

        # If all preferred profiles failed, try device default
        default_config = rs.config()
        profile = pipeline.start(default_config)
        note = "Requested profiles unavailable. Using device default profile."
        if last_error:
            note += f" Last error: {last_error}"
        return profile, None, True, note

    def _resolve_advanced_config_path(self) -> Optional[Path]:
        if self._advanced_config_path:
            return self._advanced_config_path
        env_path = os.getenv("RS_MEASURE_ADV_CONFIG")
        if env_path:
            return Path(env_path).expanduser()
        default_path = Path(__file__).with_name("realsense-advanced-config.json")
        if default_path.exists():
            return default_path
        return None

    def _load_advanced_config(self, profile: "rs.pipeline_profile") -> Optional[str]:
        path = self._resolve_advanced_config_path()
        if path is None:
            return None
        if not path.exists():
            return f"Advanced config '{path}' not found."

        device = profile.get_device()
        try:
            advanced_mode = rs.rs400_advanced_mode(device)
        except Exception as exc:  # pragma: no cover
            return f"Advanced Mode unavailable: {exc}"

        if not advanced_mode.is_enabled():
            return (
                "Advanced Mode disabled. Enable it in RealSense Viewer to apply "
                f"'{path.name}'."
            )

        try:
            data = path.read_text(encoding="utf-8")
            advanced_mode.load_json(data)
            return f"Loaded advanced config '{path.name}'."
        except Exception as exc:  # pragma: no cover
            return f"Failed to load advanced config '{path.name}': {exc}"

    def _append_profile_note(self, note: Optional[str]) -> None:
        if not note:
            return
        if self._profile_note:
            self._profile_note = f"{self._profile_note} {note}"
        else:
            self._profile_note = note

    def _publish_intrinsics(self, profile: "rs.pipeline_profile") -> None:
        try:
            stream_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            intrinsics = stream_profile.get_intrinsics()
            payload = {
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "ppx": intrinsics.ppx,
                "ppy": intrinsics.ppy,
                "width": intrinsics.width,
                "height": intrinsics.height,
            }
            self.intrinsicsAvailable.emit(payload)
        except Exception:
            pass


class DepthViewWidget(QtWidgets.QWidget):
    """Widget that shows depth frames and lets users click to sample distance."""

    pointMeasured = QtCore.pyqtSignal(float, int, int)  # distance (m), x, y

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._label = QtWidgets.QLabel("No frame yet")
        self._label.setAlignment(QtCore.Qt.AlignCenter)
        self._label.setMinimumSize(320, 240)
        self._label.setStyleSheet("background-color: #202020; color: #AAAAAA;")
        self._label.setScaledContents(True)
        self._label.installEventFilter(self)
        self._label.setMouseTracking(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)

        self._last_frame: Optional[np.ndarray] = None
        self._depth_scale: float = 0.001
        self._is_frozen = False
        self._overlay_rect: Optional[QtCore.QRect] = None
        self._aspect_ratio: float = 4.0 / 3.0
        self._max_display_depth: float = 1.0  # meters

    @QtCore.pyqtSlot(object)
    def update_frame(self, depth_frame: np.ndarray) -> None:
        if depth_frame is None or depth_frame.size == 0:
            return

        if self._is_frozen:
            return
        self._render_and_set(depth_frame)

    @QtCore.pyqtSlot(float)
    def set_depth_scale(self, scale: float) -> None:
        if scale > 0:
            self._depth_scale = scale

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is self._label and event.type() == QtCore.QEvent.MouseButtonPress:
            self._handle_click(event.pos())
        return super().eventFilter(watched, event)

    def _handle_click(self, pos: QtCore.QPoint) -> None:
        if self._last_frame is None or self._label.pixmap() is None:
            return

        label_size = self._label.size()
        depth_height, depth_width = self._last_frame.shape

        x = int(pos.x() * depth_width / max(1, label_size.width()))
        y = int(pos.y() * depth_height / max(1, label_size.height()))
        x = int(np.clip(x, 0, depth_width - 1))
        y = int(np.clip(y, 0, depth_height - 1))

        depth_units = float(self._last_frame[y, x])
        meters = depth_units * self._depth_scale

        if meters > 0:
            self.pointMeasured.emit(meters, x, y)

    def _colorize(self, depth_frame: np.ndarray) -> Optional[np.ndarray]:
        depth_float = depth_frame.astype(np.float32)
        maximum = depth_float.max()
        if maximum <= 0:
            return None

        depth_meters = depth_float * max(self._depth_scale, 1e-6)
        valid = (depth_meters > 0) & (depth_meters <= self._max_display_depth)
        depth_meters = np.clip(depth_meters, 0.0, self._max_display_depth)
        normalized = np.zeros_like(depth_meters, dtype=np.float32)
        normalized[valid] = depth_meters[valid] / self._max_display_depth
        normalized[~valid] = 1.0
        normalized = 1.0 - normalized
        return self.apply_false_color(normalized)

    def last_frame_copy(self) -> Optional[np.ndarray]:
        if self._last_frame is None:
            return None
        return self._last_frame.copy()

    def set_aspect_ratio(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self._aspect_ratio = float(width) / float(height)
            self._update_label_geometry()

    def set_max_display_depth(self, meters: float) -> None:
        if meters > 0:
            self._max_display_depth = meters
            if self._last_frame is not None:
                self._render_and_set(self._last_frame)

    def freeze_with_frame(self, depth_frame: np.ndarray) -> None:
        self._is_frozen = True
        self._render_and_set(depth_frame)

    def resume_live(self) -> None:
        self._is_frozen = False
        self._overlay_rect = None
        self._label.setText("Waiting for live frames…")

    def set_overlay_rect(self, rect: Optional[QtCore.QRect]) -> None:
        self._overlay_rect = rect
        if self._is_frozen and self._last_frame is not None:
            self._render_and_set(self._last_frame)

    def _render_and_set(self, depth_frame: np.ndarray) -> None:
        self._last_frame = depth_frame.copy()
        colorized = self._colorize(depth_frame)
        if colorized is None:
            return
        height, width, channels = colorized.shape
        bytes_per_line = channels * width
        image = QtGui.QImage(colorized.data, width, height, bytes_per_line, QtGui.QImage.Format_RGB888)
        if self._overlay_rect:
            painter = QtGui.QPainter(image)
            pen = QtGui.QPen(QtGui.QColor("#00FFC8"))
            pen.setWidth(3)
            painter.setPen(pen)
            painter.drawRect(self._overlay_rect)
            painter.end()
        self._label.setPixmap(QtGui.QPixmap.fromImage(image))
        self._update_label_geometry()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_label_geometry()

    def _update_label_geometry(self) -> None:
        if self._aspect_ratio <= 0:
            self._label.setGeometry(self.rect())
            return
        rect = self.rect()
        target_height = rect.width() / self._aspect_ratio
        if target_height > rect.height():
            target_width = rect.height() * self._aspect_ratio
            x = rect.left() + (rect.width() - target_width) / 2
            self._label.setGeometry(int(x), rect.top(), int(target_width), rect.height())
        else:
            y = rect.top() + (rect.height() - target_height) / 2
            self._label.setGeometry(rect.left(), int(y), rect.width(), int(target_height))

    @staticmethod
    def apply_false_color(normalized: np.ndarray) -> np.ndarray:
        """Apply a near-focused warm-to-cool gradient."""
        stops = np.array([0.0, 0.15, 0.35, 0.55, 0.75, 1.0], dtype=np.float32)
        colors = np.array(
            [
                [255, 244, 185],  # very near - bright warm
                [255, 209, 120],  # near orange
                [255, 150, 70],   # orange/red
                [90, 200, 150],   # green-teal
                [60, 120, 210],   # blue
                [18, 30, 75],     # far - deep blue
            ],
            dtype=np.float32,
        )
        flat = normalized.reshape(-1)
        r = np.interp(flat, stops, colors[:, 0])
        g = np.interp(flat, stops, colors[:, 1])
        b = np.interp(flat, stops, colors[:, 2])
        colorized = np.stack([r, g, b], axis=-1).reshape(
            normalized.shape[0], normalized.shape[1], 3
        )
        return colorized.astype(np.uint8)


class ProjectionView(QtWidgets.QGraphicsView):
    """Zoomable 2D projection with rubber-band selection."""

    selectionFinished = QtCore.pyqtSignal(float, float, float, float)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setScene(QtWidgets.QGraphicsScene(self))
        self._pixmap_item = QtWidgets.QGraphicsPixmapItem()
        self.scene().addItem(self._pixmap_item)
        pen = QtGui.QPen(QtGui.QColor("#00ffc8"))
        pen.setWidth(2)
        self._selection_item = self.scene().addRect(QtCore.QRectF(), pen)
        self._selection_item.setVisible(False)
        self._selection = (0.0, 1.0, 0.0, 1.0)
        self._rubber_band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Rectangle, self)
        self._rubber_origin = QtCore.QPoint()
        self._pixmap_size = QtCore.QSizeF(1.0, 1.0)
        self._zoom = 1.0
        self._min_zoom = 0.2
        self._max_zoom = 15.0
        self._ruler_items: List[QtWidgets.QGraphicsItem] = []
        self._ruler_config: Optional[Tuple[float, str, float]] = None

        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QtGui.QPainter.Antialiasing, False)
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor("#f2f2f2")))
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setMinimumSize(220, 180)

    def set_image(self, image: np.ndarray) -> None:
        if image.ndim == 2:
            height, width = image.shape
            buffer = np.require(image, np.uint8, "C")
            qimage = QtGui.QImage(buffer.data, width, height, width, QtGui.QImage.Format_Grayscale8).copy()
        elif image.ndim == 3 and image.shape[2] == 3:
            height, width, _ = image.shape
            buffer = np.require(image, np.uint8, "C")
            qimage = QtGui.QImage(
                buffer.data, width, height, 3 * width, QtGui.QImage.Format_RGB888
            ).copy()
        else:
            raise ValueError("Projection image must be grayscale or RGB.")
        self._clear_ruler()
        self._pixmap_item.setPixmap(QtGui.QPixmap.fromImage(qimage))
        self._pixmap_size = QtCore.QSizeF(qimage.width(), qimage.height())
        self._selection = (0.0, 1.0, 0.0, 1.0)
        self._selection_item.setVisible(True)
        self._reset_view()
        self._rebuild_ruler()

    def clear(self, message: str = "") -> None:
        self._pixmap_item.setPixmap(QtGui.QPixmap())
        self._selection_item.setVisible(False)
        self._selection = (0.0, 1.0, 0.0, 1.0)
        self._clear_ruler()
        self.resetTransform()
        self._zoom = 1.0
        if message:
            self.setToolTip(message)

    def set_depth_ruler(self, max_value: float, unit: str = "m", step: Optional[float] = None) -> None:
        """Enable a horizontal ruler from 0 to max_value (scene units)."""
        if max_value <= 0:
            self._ruler_config = None
            self._clear_ruler()
            return
        if step is None:
            step = self._auto_ruler_step(max_value)
        self._ruler_config = (max_value, unit, step)
        self._rebuild_ruler()

    def _auto_ruler_step(self, max_value: float) -> float:
        if max_value <= 0.2:
            return 0.02
        if max_value <= 0.5:
            return 0.05
        return 0.1

    def _clear_ruler(self) -> None:
        for item in self._ruler_items:
            self.scene().removeItem(item)
        self._ruler_items.clear()

    def _rebuild_ruler(self) -> None:
        self._clear_ruler()
        if self._ruler_config is None or self._pixmap_item.pixmap().isNull():
            return
        max_value, unit, step = self._ruler_config
        width = self._pixmap_size.width()
        if width <= 0 or max_value <= 0:
            return

        pen = QtGui.QPen(QtGui.QColor("#ffffff"))
        pen.setWidth(1)
        font = QtGui.QFont()
        font.setPixelSize(12)
        font.setBold(True)

        value = 0.0
        while value <= max_value + 1e-6:
            x = (value / max_value) * width
            line = QtWidgets.QGraphicsLineItem(x, 0, x, 12)
            line.setPen(pen)
            self.scene().addItem(line)
            self._ruler_items.append(line)

            text = QtWidgets.QGraphicsTextItem(f"{value:.2f}{unit}")
            text.setDefaultTextColor(QtGui.QColor("#ffffff"))
            text.setFont(font)
            rect = text.boundingRect()
            text.setPos(x - rect.width() / 2.0, 12)
            self.scene().addItem(text)
            self._ruler_items.append(text)

            value += step

    def set_selection_norm(self, x0: float, x1: float, y0: float, y1: float) -> None:
        self._selection = (
            float(np.clip(min(x0, x1), 0.0, 1.0)),
            float(np.clip(max(x0, x1), 0.0, 1.0)),
            float(np.clip(min(y0, y1), 0.0, 1.0)),
            float(np.clip(max(y0, y1), 0.0, 1.0)),
        )
        self._update_selection_item()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        new_zoom = float(np.clip(self._zoom * factor, self._min_zoom, self._max_zoom))
        factor = new_zoom / self._zoom
        self._zoom = new_zoom
        self.scale(factor, factor)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton and not self._pixmap_item.pixmap().isNull():
            self._rubber_origin = event.pos()
            self._rubber_band.setGeometry(QtCore.QRect(self._rubber_origin, QtCore.QSize()))
            self._rubber_band.show()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._rubber_band.isVisible():
            rect = QtCore.QRect(self._rubber_origin, event.pos()).normalized()
            self._rubber_band.setGeometry(rect)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton and self._rubber_band.isVisible():
            rect = self._rubber_band.geometry().normalized()
            self._rubber_band.hide()
            if rect.width() > 6 and rect.height() > 6:
                p0 = self._view_to_norm(rect.topLeft())
                p1 = self._view_to_norm(rect.bottomRight())
                if p0 and p1:
                    self._selection = (
                        min(p0[0], p1[0]),
                        max(p0[0], p1[0]),
                        min(p0[1], p1[1]),
                        max(p0[1], p1[1]),
                    )
                    self._update_selection_item()
                    self.selectionFinished.emit(*self._selection)
        else:
            super().mouseReleaseEvent(event)

    def _view_to_norm(self, point: QtCore.QPoint) -> Optional[Tuple[float, float]]:
        if self._pixmap_item.pixmap().isNull():
            return None
        scene_pt = self.mapToScene(point)
        item_pt = self._pixmap_item.mapFromScene(scene_pt)
        x = np.clip(item_pt.x(), 0.0, self._pixmap_size.width()) / max(self._pixmap_size.width(), 1.0)
        y = np.clip(item_pt.y(), 0.0, self._pixmap_size.height()) / max(self._pixmap_size.height(), 1.0)
        return float(x), float(y)

    def _update_selection_item(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            self._selection_item.setVisible(False)
            return
        x0, x1, y0, y1 = self._selection
        rect = QtCore.QRectF(
            x0 * self._pixmap_size.width(),
            y0 * self._pixmap_size.height(),
            (x1 - x0) * self._pixmap_size.width(),
            (y1 - y0) * self._pixmap_size.height(),
        )
        self._selection_item.setRect(rect)
        self._selection_item.setVisible(True)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._pixmap_item.pixmap().isNull():
            return
        if abs(self._zoom - 1.0) < 1e-3:
            self._fit_pixmap()

    def _reset_view(self) -> None:
        self._zoom = 1.0
        self._fit_pixmap()

    def _fit_pixmap(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, QtCore.Qt.KeepAspectRatio)
        self._update_selection_item()


class RangeSpinBox(QtWidgets.QGroupBox):
    """Coupled min/max spin boxes for numeric range selection."""

    rangeChanged = QtCore.pyqtSignal(float, float)
    editingFinished = QtCore.pyqtSignal()

    def __init__(
        self,
        title: str,
        decimals: int = 0,
        step: float = 1.0,
        suffix: str = "",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(title, parent)
        self._updating = False
        self._min_spin = QtWidgets.QDoubleSpinBox()
        self._max_spin = QtWidgets.QDoubleSpinBox()
        for spin in (self._min_spin, self._max_spin):
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setAlignment(QtCore.Qt.AlignRight)
        layout = QtWidgets.QHBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Min:"))
        layout.addWidget(self._min_spin)
        layout.addWidget(QtWidgets.QLabel("Max:"))
        layout.addWidget(self._max_spin)

        self._min_spin.valueChanged.connect(self._emit_range)
        self._max_spin.valueChanged.connect(self._emit_range)
        self._min_spin.editingFinished.connect(self.editingFinished)
        self._max_spin.editingFinished.connect(self.editingFinished)

    def configure(self, minimum: float, maximum: float, step: float, decimals: int, suffix: str = "") -> None:
        self._updating = True
        for spin in (self._min_spin, self._max_spin):
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setRange(minimum, maximum)
        self._min_spin.setValue(minimum)
        self._max_spin.setValue(maximum)
        self._updating = False

    def set_values(self, minimum: float, maximum: float) -> None:
        self._updating = True
        self._min_spin.setValue(minimum)
        self._max_spin.setValue(maximum)
        self._updating = False

    def values(self) -> Tuple[float, float]:
        return self._min_spin.value(), self._max_spin.value()

    def _emit_range(self) -> None:
        if self._updating:
            return
        minimum = min(self._min_spin.value(), self._max_spin.value())
        maximum = max(self._min_spin.value(), self._max_spin.value())
        if minimum != self._min_spin.value():
            self._min_spin.blockSignals(True)
            self._min_spin.setValue(minimum)
            self._min_spin.blockSignals(False)
        if maximum != self._max_spin.value():
            self._max_spin.blockSignals(True)
            self._max_spin.setValue(maximum)
            self._max_spin.blockSignals(False)
        self.rangeChanged.emit(minimum, maximum)


class PointCloudWidget(QtWidgets.QGroupBox):
    """Matplotlib-based 3D scatter display."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__("3D Point Cloud", parent)
        self._has_mpl = FigureCanvas is not None and Figure is not None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        if not self._has_mpl:
            label = QtWidgets.QLabel(
                "Install matplotlib to enable the 3D point cloud preview."
            )
            label.setWordWrap(True)
            label.setAlignment(QtCore.Qt.AlignCenter)
            layout.addWidget(label)
            self._figure = None
            self._canvas = None
            self._ax = None
            return

        self._figure = Figure(figsize=(5.0, 4.0), tight_layout=True)
        self._canvas = FigureCanvas(self._figure)
        self._canvas.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        layout.addWidget(self._canvas)
        self._ax = self._figure.add_subplot(111, projection="3d")
        self._status_label = QtWidgets.QLabel("Capture a snapshot to visualize 3D points.")
        self._status_label.setAlignment(QtCore.Qt.AlignCenter)
        self._status_label.setStyleSheet("color: #777777; font-size: 11px; padding: 4px;")
        layout.addWidget(self._status_label)
        self._init_axes()

    def _init_axes(self) -> None:
        if not self._has_mpl:
            return
        self._ax.clear()
        self._ax.set_xlabel("X (m)")
        self._ax.set_ylabel("Y (m)")
        self._ax.set_zlabel("Z (m)")
        self._ax.view_init(elev=20.0, azim=-60.0)
        self._ax.grid(True, linestyle=":", linewidth=0.5)
        self._canvas.draw_idle()

    def clear(self, message: str = "Capture a snapshot to visualize 3D points.") -> None:
        if not self._has_mpl:
            return
        self._init_axes()
        self._status_label.setText(message)

    def update_point_cloud(
        self,
        points_m: Optional[np.ndarray],
        colors_rgb: Optional[np.ndarray] = None,
        obb_corners: Optional[np.ndarray] = None,
    ) -> None:
        if not self._has_mpl:
            return
        if points_m is None or points_m.size == 0:
            self.clear("No valid points inside the selected region.")
            return

        self._ax.clear()
        self._ax.set_xlabel("X (m)")
        self._ax.set_ylabel("Y (m)")
        self._ax.set_zlabel("Z (m)")
        self._ax.set_box_aspect((1.0, 1.0, 1.0))

        if (
            colors_rgb is not None
            and colors_rgb.shape[0] == points_m.shape[0]
            and colors_rgb.shape[1] >= 3
        ):
            colors_norm = np.clip(colors_rgb[:, :3].astype(np.float32) / 255.0, 0.0, 1.0)
            self._ax.scatter(
                points_m[:, 0],
                points_m[:, 1],
                points_m[:, 2],
                s=2,
                c=colors_norm,
                depthshade=False,
            )
        else:
            self._ax.scatter(
                points_m[:, 0],
                points_m[:, 1],
                points_m[:, 2],
                s=2,
                c=points_m[:, 2],
                cmap="viridis",
                alpha=0.8,
            )

        mins = points_m.min(axis=0)
        maxs = points_m.max(axis=0)
        center = (mins + maxs) / 2.0
        max_range = float(np.max(maxs - mins))
        if max_range < 1e-3:
            max_range = 1e-3
        half_range = max_range / 2.0
        self._ax.set_xlim(center[0] - half_range, center[0] + half_range)
        self._ax.set_ylim(center[1] - half_range, center[1] + half_range)
        self._ax.set_zlim(center[2] - half_range, center[2] + half_range)

        if obb_corners is not None:
            self._draw_box(obb_corners)

        self._status_label.setText(
            f"Rendering {points_m.shape[0]} points. Adjust the sliders to refine the crop."
        )
        self._canvas.draw_idle()

    def _draw_box(self, corners: np.ndarray) -> None:
        if not self._has_mpl:
            return
        
        # Edges for a hexahedron (cube-like)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0), # Bottom face
            (4, 5), (5, 6), (6, 7), (7, 4), # Top face
            (0, 4), (1, 5), (2, 6), (3, 7), # Vertical pillars
        ]
        
        for start, end in edges:
            self._ax.plot(
                [corners[start, 0], corners[end, 0]],
                [corners[start, 1], corners[end, 1]],
                [corners[start, 2], corners[end, 2]],
                color="#ff00ff", # Magenta for PCA box
                linewidth=2.0,
            )


class CameraInfoPanel(QtWidgets.QGroupBox):
    """Displays live camera metadata and suggested quality tips."""

    def __init__(self, title: str = "Camera Info", parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(title, parent)
        self._form_layout = QtWidgets.QFormLayout()
        self._form_layout.setLabelAlignment(QtCore.Qt.AlignLeft)
        self.setLayout(self._form_layout)
        self._labels: Dict[str, QtWidgets.QLabel] = {}

        tips = (
            "Tips: Use 'High Accuracy' preset. Keep subject 0.2-5m away."
        )
        self._tips_label = QtWidgets.QLabel(tips)
        self._tips_label.setWordWrap(True)
        self._tips_label.setStyleSheet("color: #888888; font-size: 11px;")
        self._form_layout.addRow(self._tips_label)

    @QtCore.pyqtSlot(dict)
    def update_info(self, info: Dict[str, str]) -> None:
        for key, value in info.items():
            if key not in self._labels:
                label = QtWidgets.QLabel(value)
                label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                self._labels[key] = label
                key_label = QtWidgets.QLabel(f"{key}:")
                key_label.setStyleSheet("font-weight: bold;")
                self._form_layout.insertRow(self._form_layout.rowCount() - 1, key_label, label)
            else:
                self._labels[key].setText(value)


class MeasurementSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str, int)

    def __init__(self) -> None:
        super().__init__()


class MeasurementTask(QtCore.QRunnable):
    """Runs heavy point-cloud calculations off the UI thread."""

    MAX_POINTS = 20000

    def __init__(self, params: Dict[str, object]) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._params = params
        self.signals = MeasurementSignals()

    def run(self) -> None:  # pragma: no cover - thread pool work
        try:
            result = self._compute()
            self.signals.finished.emit(result)
        except ValueError as exc:
            self.signals.failed.emit(str(exc), self._params["capture_id"])
        except Exception as exc:
            self.signals.failed.emit(f"Measurement error: {exc}", self._params["capture_id"])

    def _compute(self) -> Dict[str, object]:
        frame = self._params["frame"]
        assert isinstance(frame, np.ndarray)
        x0 = int(self._params["x0"])
        x1 = int(self._params["x1"])
        y0 = int(self._params["y0"])
        y1 = int(self._params["y1"])
        z_min_mm = int(self._params["z_min_mm"])
        z_max_mm = int(self._params["z_max_mm"])
        depth_scale = float(self._params["depth_scale"])
        intrinsics = dict(self._params["intrinsics"])  # shallow copy
        capture_id = int(self._params["capture_id"])
        color_frame = self._params.get("color_frame")
        if not isinstance(color_frame, np.ndarray):
            color_frame = None

        region = frame[y0:y1, x0:x1].astype(np.float32)
        if region.size == 0:
            raise ValueError("Selected region is empty.")

        depth_m = region * depth_scale
        mask = region > 0
        z_min = z_min_mm / 1000.0
        z_max = z_max_mm / 1000.0
        mask &= (depth_m >= z_min) & (depth_m <= z_max)
        if not mask.any():
            raise ValueError("No valid points inside the selected region.")

        yy, xx = np.indices(region.shape)
        xx = xx + x0
        yy = yy + y0
        z = depth_m[mask]
        if z.size < 20:
            raise ValueError("Not enough valid points to compute dimensions.")

        fx = float(intrinsics["fx"])
        fy = float(intrinsics["fy"])
        ppx = float(intrinsics["ppx"])
        ppy = float(intrinsics["ppy"])

        # Back-project to 3D
        x = ((xx[mask] - ppx) / fx) * z
        y = ((yy[mask] - ppy) / fy) * z * -1.0
        
        # Full point cloud for analysis
        full_points = np.column_stack((x, y, z))
        full_colors = self._extract_colors(
            color_frame,
            mask,
            x0,
            x1,
            y0,
            y1,
            z,
            z_min,
            z_max,
        )

        # 1. Clean the cloud (simple statistical outlier removal)
        # We filter points that are more than 2.5 std devs from the mean in any dimension
        mean = np.mean(full_points, axis=0)
        std = np.std(full_points, axis=0)
        # Avoid division by zero
        std[std < 1e-6] = 1.0 
        z_scores = np.abs((full_points - mean) / std)
        # Keep points where z-score < 2.5 in all dimensions (rough box filter)
        clean_mask = (z_scores < 2.5).all(axis=1)
        
        if np.sum(clean_mask) > 20:
            clean_points = full_points[clean_mask]
        else:
            clean_points = full_points

        # 2. PCA for Oriented Bounding Box
        obb_corners, pca_dims, eigenvectors = self._compute_pca_obb(clean_points)

        # 3. Downsample for display
        if full_points.shape[0] > self.MAX_POINTS:
            idx = np.linspace(0, full_points.shape[0] - 1, self.MAX_POINTS).astype(int)
            display_points = full_points[idx]
            display_colors = full_colors[idx]
        else:
            display_points = full_points
            display_colors = full_colors

        # Calculate axis-aligned metrics for fallback/comparison
        avg_depth = float(z.mean())
        
        # Return everything
        return {
            "capture_id": capture_id,
            "overlay_rect": (x0, y0, x1 - x0, y1 - y0),
            "width_m": float(pca_dims[1]),  # 2nd largest (width?)
            "height_m": float(pca_dims[2]), # Smallest (thickness?)
            "length_m": float(pca_dims[0]), # Largest (length)
            "pca_dims": pca_dims,
            "avg_depth_m": avg_depth,
            "points_display": display_points,
            "colors_display": display_colors,
            "points_full": full_points,
            "colors_full": full_colors,
            "point_count": int(z.size),
            "obb_corners": obb_corners,
        }

    def _compute_pca_obb(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Oriented Bounding Box using PCA."""
        if points.shape[0] < 4:
            return np.zeros((8, 3)), np.zeros(3), np.eye(3)

        # Centroid
        mean = np.mean(points, axis=0)
        centered = points - mean

        # PCA
        cov = np.cov(centered, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)

        # Sort by eigenvalue descending (L, W, H)
        order = np.argsort(vals)[::-1]
        vecs = vecs[:, order]

        # Rotate points to PCA frame
        rotated = centered @ vecs
        min_pt = rotated.min(axis=0)
        max_pt = rotated.max(axis=0)

        dimensions = max_pt - min_pt

        # Corners in PCA frame (8 combinations of min/max)
        corners_pca = np.array([
            [min_pt[0], min_pt[1], min_pt[2]],
            [max_pt[0], min_pt[1], min_pt[2]],
            [max_pt[0], max_pt[1], min_pt[2]],
            [min_pt[0], max_pt[1], min_pt[2]],
            [min_pt[0], min_pt[1], max_pt[2]],
            [max_pt[0], min_pt[1], max_pt[2]],
            [max_pt[0], max_pt[1], max_pt[2]],
            [min_pt[0], max_pt[1], max_pt[2]],
        ])

        # Transform back to world
        corners = corners_pca @ vecs.T + mean
        
        return corners, dimensions, vecs

    def _extract_colors(
        self,
        color_frame: Optional[np.ndarray],
        mask: np.ndarray,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        z: np.ndarray,
        z_min: float,
        z_max: float,
    ) -> np.ndarray:
        """Return per-point RGB colors; fall back to depth-based intensity."""
        if color_frame is not None and color_frame.ndim == 3 and color_frame.shape[2] >= 3:
            try:
                roi = color_frame[y0:y1, x0:x1]
                if roi.shape[0] == mask.shape[0] and roi.shape[1] == mask.shape[1]:
                    sampled = roi[mask]
                    if sampled.size:
                        return sampled[:, :3].astype(np.uint8)
            except Exception:
                pass

        depth_span = max(z_max - z_min, 1e-6)
        normalized = 1.0 - np.clip((z - z_min) / depth_span, 0.0, 1.0)
        gray = (normalized * 255.0).astype(np.uint8)
        return np.repeat(gray[:, None], 3, axis=1)

class MainWindow(QtWidgets.QMainWindow):
    """Primary application window."""

    def __init__(self, advanced_config_path: Optional[Path] = None) -> None:
        super().__init__()
        self.setWindowTitle("RealSense Quick Measure")
        self.resize(1280, 800)

        self._worker = RealSenseWorker(advanced_config_path=advanced_config_path)
        self._depth_view = DepthViewWidget()
        self._camera_info = CameraInfoPanel()
        self._point_cloud = PointCloudWidget()
        self._front_view = ProjectionView()
        self._side_view = ProjectionView()
        self._width_range = RangeSpinBox("Width range (px)", decimals=0, step=1.0, suffix=" px")
        self._height_range = RangeSpinBox("Height range (px)", decimals=0, step=1.0, suffix=" px")
        self._depth_range = RangeSpinBox("Depth range (mm)", decimals=1, step=10.0, suffix=" mm")

        self._start_button = QtWidgets.QPushButton("Start Stream")
        self._stop_button = QtWidgets.QPushButton("Stop Stream")
        self._stop_button.setEnabled(False)
        self._capture_button = QtWidgets.QPushButton("Capture Snapshot")
        self._capture_button.setEnabled(False)
        self._resume_button = QtWidgets.QPushButton("Resume Live View")
        self._resume_button.setEnabled(False)
        self._save_button = QtWidgets.QPushButton("Save Outputs")
        self._save_button.setEnabled(False)

        self._status_label = QtWidgets.QLabel("Idle")
        self._status_label.setAlignment(QtCore.Qt.AlignCenter)
        self._status_label.setStyleSheet("font-weight: bold; color: #444;")

        self._measurement_label = QtWidgets.QLabel("Click depth image for spot distance.")
        self._measurement_label.setAlignment(QtCore.Qt.AlignCenter)
        self._measurement_label.setStyleSheet("font-size: 16px; color: #666;")

        self._dimension_label = QtWidgets.QLabel("Capture a frame to measure dimensions.")
        self._dimension_label.setWordWrap(True)
        self._dimension_label.setAlignment(QtCore.Qt.AlignLeft)
        self._dimension_label.setStyleSheet("font-size: 18px; padding: 6px;")

        self._captured_frame: Optional[np.ndarray] = None
        self._captured_color_frame: Optional[np.ndarray] = None
        self._depth_scale_value: float = 0.001
        self._intrinsics: Optional[Dict[str, float]] = None
        self._frame_width: int = 0
        self._frame_height: int = 0
        self._selection: Dict[str, Tuple[float, float]] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
        }
        self._depth_range_mm: Tuple[float, float] = (0.0, 0.0)
        self._projection_ready = False
        self._updating_from_spin = False
        self._updating_from_view = False
        self._max_interest_depth_m = 1.0
        self._thread_pool = QtCore.QThreadPool.globalInstance()
        self._measurement_task_active = False
        self._pending_measurement: Optional[Dict[str, object]] = None
        self._active_capture_id = 0
        self._depth_view.set_max_display_depth(self._max_interest_depth_m)
        self._last_color_frame: Optional[np.ndarray] = None
        self._last_measurement_result: Optional[Dict[str, object]] = None
        self._output_root = Path(__file__).resolve().parent / "output"

        self._apply_styles()
        self._build_layout()
        self._connect_signals()

    def _apply_styles(self) -> None:
        """Normalize fonts and paddings so the UI reads clearly on every platform."""
        base_font = QtGui.QFont(self.font())
        base_font.setPointSize(11)
        self.setFont(base_font)

        accent_font = QtGui.QFont(base_font)
        accent_font.setPointSize(12)
        accent_font.setBold(True)
        self._status_label.setFont(accent_font)
        self._status_label.setStyleSheet("color: #2f7ac9; padding: 4px;")

        info_font = QtGui.QFont(base_font)
        info_font.setPointSize(13)
        info_font.setBold(True)
        self._dimension_label.setFont(info_font)
        self._dimension_label.setStyleSheet(
            "font-size: 13px; padding: 10px; border: 1px solid #e0e0e0; "
            "border-radius: 6px; background-color: #f7f7f7;"
        )

        self._measurement_label.setStyleSheet("font-size: 14px; color: #4a4a4a; padding: 4px 0;")

        for button in (
            self._start_button,
            self._stop_button,
            self._capture_button,
            self._resume_button,
            self._save_button,
        ):
            button.setMinimumHeight(36)

        # Give the main preview widgets comfortable default sizes so the splitter layout feels balanced.
        self._depth_view.setMinimumWidth(420)
        self._point_cloud.setMinimumWidth(320)
        self._point_cloud.setMinimumHeight(260)

    def _build_layout(self) -> None:
        controls_layout = QtWidgets.QVBoxLayout()
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(12)
        actions_group = QtWidgets.QGroupBox("Actions")
        actions_layout = QtWidgets.QVBoxLayout(actions_group)
        actions_layout.setSpacing(8)
        actions_layout.addWidget(self._start_button)
        actions_layout.addWidget(self._stop_button)
        actions_layout.addWidget(self._capture_button)
        actions_layout.addWidget(self._resume_button)
        actions_layout.addWidget(self._save_button)
        actions_layout.addWidget(self._status_label)
        controls_layout.addWidget(actions_group)
        controls_layout.addWidget(self._camera_info)
        controls_layout.addStretch()

        controls_widget = QtWidgets.QWidget()
        controls_widget.setLayout(controls_layout)
        controls_widget.setFixedWidth(250)

        depth_group = QtWidgets.QGroupBox("Depth preview")
        depth_layout = QtWidgets.QVBoxLayout(depth_group)
        depth_layout.addWidget(self._depth_view)
        depth_layout.addWidget(self._measurement_label)

        front_group = QtWidgets.QGroupBox("Front view")
        fg_layout = QtWidgets.QVBoxLayout(front_group)
        fg_layout.addWidget(self._front_view)

        side_group = QtWidgets.QGroupBox("Side view")
        sg_layout = QtWidgets.QVBoxLayout(side_group)
        sg_layout.addWidget(self._side_view)

        spin_layout = QtWidgets.QVBoxLayout()
        spin_layout.setSpacing(10)
        spin_layout.addWidget(self._width_range)
        spin_layout.addWidget(self._height_range)
        spin_layout.addWidget(self._depth_range)
        spin_layout.addStretch()

        projections_layout = QtWidgets.QHBoxLayout()
        projections_layout.setSpacing(12)
        projections_layout.addWidget(front_group, 2)
        projections_layout.addWidget(side_group, 2)
        projections_layout.addLayout(spin_layout, 1)

        crop_group = QtWidgets.QGroupBox("Crop box")
        crop_group.setLayout(projections_layout)

        result_group = QtWidgets.QGroupBox("Measurement result")
        result_layout = QtWidgets.QVBoxLayout(result_group)
        result_layout.addWidget(self._dimension_label)

        for box in (
            actions_group,
            depth_group,
            front_group,
            side_group,
            crop_group,
            result_group,
            self._point_cloud,
        ):
            box.setStyleSheet(GROUPBOX_STYLE)

        preview_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        preview_splitter.addWidget(depth_group)
        preview_splitter.addWidget(self._point_cloud)
        preview_splitter.setChildrenCollapsible(False)
        preview_splitter.setStretchFactor(0, 3)
        preview_splitter.setStretchFactor(1, 2)

        bottom_widget = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(12)
        bottom_layout.addWidget(crop_group)
        bottom_layout.addWidget(result_group)

        main_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        main_splitter.addWidget(preview_splitter)
        main_splitter.addWidget(bottom_widget)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 2)

        container = QtWidgets.QWidget()
        main_layout = QtWidgets.QHBoxLayout(container)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)
        main_layout.addWidget(controls_widget)
        main_layout.addWidget(main_splitter, 1)
        self.setCentralWidget(container)

        self._front_view.setEnabled(False)
        self._side_view.setEnabled(False)
        self._width_range.setEnabled(False)
        self._height_range.setEnabled(False)
        self._depth_range.setEnabled(False)

    def _connect_signals(self) -> None:
        self._start_button.clicked.connect(self.start_stream)
        self._stop_button.clicked.connect(self.stop_stream)
        self._capture_button.clicked.connect(self._capture_snapshot)
        self._resume_button.clicked.connect(self._resume_live_view)
        self._worker.frameReady.connect(self._depth_view.update_frame)
        self._worker.statusChanged.connect(self._on_status)
        self._worker.errorOccurred.connect(self._show_error)
        self._worker.cameraInfoAvailable.connect(self._camera_info.update_info)
        self._worker.depthScaleChanged.connect(self._handle_depth_scale)
        self._worker.intrinsicsAvailable.connect(self._set_intrinsics)
        self._worker.colorFrameReady.connect(self._update_color_frame)
        self._depth_view.pointMeasured.connect(self._update_measurement)
        self._front_view.selectionFinished.connect(self._handle_front_selection)
        self._side_view.selectionFinished.connect(self._handle_side_selection)
        self._width_range.rangeChanged.connect(self._handle_width_spin_change)
        self._height_range.rangeChanged.connect(self._handle_height_spin_change)
        self._depth_range.rangeChanged.connect(self._handle_depth_spin_change)
        self._width_range.editingFinished.connect(self._enqueue_measurement_from_selection)
        self._height_range.editingFinished.connect(self._enqueue_measurement_from_selection)
        self._depth_range.editingFinished.connect(self._enqueue_measurement_from_selection)
        self._save_button.clicked.connect(self._save_outputs)

    def start_stream(self) -> None:
        self._worker.start_stream()

    def stop_stream(self) -> None:
        self._worker.stop_stream()

    def _on_status(self, status: str) -> None:
        self._status_label.setText(status)
        lower = status.lower()
        is_streaming = lower.startswith("streaming")
        is_starting = lower.startswith("starting")
        self._start_button.setEnabled(not (is_streaming or is_starting))
        self._stop_button.setEnabled(is_streaming or is_starting)
        self._capture_button.setEnabled(is_streaming and not self._is_frozen_view())
        if not is_streaming:
            self._resume_button.setEnabled(False)

    def _update_measurement(self, meters: float, x: int, y: int) -> None:
        self._measurement_label.setText(
            f"Spot: ({x}, {y}) → {meters * 1000:.1f} mm"
        )

    @QtCore.pyqtSlot(object)
    def _update_color_frame(self, frame: np.ndarray) -> None:
        if frame is None:
            return
        self._last_color_frame = frame.copy()

    def _show_error(self, message: str) -> None:
        QtWidgets.QMessageBox.warning(self, "RealSense Error", message)
        self._status_label.setText("Error")
        self._start_button.setEnabled(True)
        self._stop_button.setEnabled(False)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # type: ignore[override]
        self._worker.stop_stream()
        super().closeEvent(event)

    def _handle_depth_scale(self, scale: float) -> None:
        if scale <= 0:
            return
        self._depth_scale_value = scale
        self._depth_view.set_depth_scale(scale)

    def _set_intrinsics(self, data: Dict[str, float]) -> None:
        self._intrinsics = data
        width = int(data.get("width", 0))
        height = int(data.get("height", 0))
        if width > 0 and height > 0:
            self._depth_view.set_aspect_ratio(width, height)
        self._enqueue_measurement_from_selection()

    def _capture_snapshot(self) -> None:
        frame = self._depth_view.last_frame_copy()
        if frame is None:
            self._dimension_label.setText("No frame available.")
            return
        if not self._intrinsics:
            self._dimension_label.setText("Camera intrinsics unavailable.")
            return
        if not self._prepare_projection_images(frame):
            self._dimension_label.setText("Unable to build projections for this frame.")
            return

        self._active_capture_id += 1
        self._pending_measurement = None
        self._captured_frame = frame
        if (
            self._last_color_frame is not None
            and self._last_color_frame.shape[0] == frame.shape[0]
            and self._last_color_frame.shape[1] == frame.shape[1]
        ):
            self._captured_color_frame = self._last_color_frame.copy()
        else:
            self._captured_color_frame = None
        self._last_measurement_result = None
        self._depth_view.freeze_with_frame(frame)
        self._dimension_label.setText("Draw a box or adjust the numeric ranges.")
        self._point_cloud.clear("Select a crop to update the 3D view.")
        self._capture_button.setEnabled(False)
        self._resume_button.setEnabled(True)
        self._save_button.setEnabled(False)
        self._enqueue_measurement_from_selection()

    def _prepare_projection_images(self, frame: np.ndarray) -> bool:
        depth_mm = frame.astype(np.float32) * self._depth_scale_value * 1000.0
        threshold_mm = self._max_interest_depth_m * 1000.0
        valid = (depth_mm > 0) & (depth_mm <= threshold_mm)
        if not np.any(valid):
            return False

        coords = np.argwhere(valid)
        y_idx = coords[:, 0]
        x_idx = coords[:, 1]
        z_vals = depth_mm[valid]
        z_min = 0.0
        z_max = self._max_interest_depth_m * 1000.0
        if z_max - z_min < 1.0:
            z_max = z_min + 1.0
        depth_bins = 512
        depth_idx = np.clip(
            ((z_vals - z_min) / (z_max - z_min) * (depth_bins - 1)).astype(np.int32),
            0,
            depth_bins - 1,
        )

        width = frame.shape[1]
        height = frame.shape[0]
        front_img = self._colorize_frame_for_projection(frame)
        side_hist = np.zeros((height, depth_bins), dtype=np.uint32)
        np.add.at(side_hist, (y_idx, depth_idx), 1)

        side_img = self._hist_to_color_image(side_hist, "col")

        self._front_view.set_image(front_img)
        self._side_view.set_image(side_img)
        self._side_view.set_depth_ruler(z_max / 1000.0, "m")
        self._front_view.setEnabled(True)
        self._side_view.setEnabled(True)

        self._frame_width = width
        self._frame_height = height
        self._depth_range_mm = (z_min, z_max)
        self._selection = {
            "x": (0.0, width - 1.0),
            "y": (0.0, height - 1.0),
            "z": (z_min, z_max),
        }
        self._projection_ready = True

        self._width_range.configure(0, width - 1, 1.0, 0, " px")
        self._height_range.configure(0, height - 1, 1.0, 0, " px")
        self._depth_range.configure(z_min, z_max, 10.0, 1, " mm")
        self._width_range.setEnabled(True)
        self._height_range.setEnabled(True)
        self._depth_range.setEnabled(True)

        self._update_spinboxes_from_selection()
        self._update_projection_views_from_selection()
        return True

    def _hist_to_color_image(self, hist: np.ndarray, depth_axis: str) -> np.ndarray:
        if hist.max() == 0:
            return np.zeros((*hist.shape, 3), dtype=np.uint8)
        intens = np.log1p(hist.astype(np.float32))
        intens /= intens.max()

        if depth_axis == "row":
            depth_norm = np.linspace(0.0, 1.0, hist.shape[0], dtype=np.float32)[:, None]
            base = DepthViewWidget.apply_false_color(depth_norm)
            base = np.repeat(base, hist.shape[1], axis=1)
        else:
            depth_norm = np.linspace(0.0, 1.0, hist.shape[1], dtype=np.float32)[None, :]
            base = DepthViewWidget.apply_false_color(depth_norm)
            base = np.repeat(base, hist.shape[0], axis=0)

        image = base.astype(np.float32) * intens[..., None]
        return np.clip(image, 0, 255).astype(np.uint8)

    def _colorize_frame_for_projection(self, frame: np.ndarray) -> np.ndarray:
        depth_float = frame.astype(np.float32)
        depth_m = depth_float * max(self._depth_scale_value, 1e-6)
        valid = (depth_m > 0) & (depth_m <= self._max_interest_depth_m)
        depth_m = np.clip(depth_m, 0.0, self._max_interest_depth_m)
        normalized = np.zeros_like(depth_m, dtype=np.float32)
        normalized[valid] = depth_m[valid] / self._max_interest_depth_m
        normalized[~valid] = 1.0
        normalized = 1.0 - normalized
        return DepthViewWidget.apply_false_color(normalized)

    def _update_spinboxes_from_selection(self) -> None:
        if not self._projection_ready:
            return
        self._updating_from_spin = True
        self._width_range.set_values(*self._selection["x"])
        self._height_range.set_values(*self._selection["y"])
        self._depth_range.set_values(*self._selection["z"])
        self._updating_from_spin = False

    def _update_projection_views_from_selection(self) -> None:
        if not self._projection_ready:
            return
        width = max(self._frame_width - 1, 1)
        height = max(self._frame_height - 1, 1)
        z_min, z_max = self._depth_range_mm
        depth_span = max(z_max - z_min, 1.0)
        x0_norm = self._selection["x"][0] / width
        x1_norm = self._selection["x"][1] / width
        y0_norm = self._selection["y"][0] / height
        y1_norm = self._selection["y"][1] / height
        self._front_view.set_selection_norm(x0_norm, x1_norm, y0_norm, y1_norm)
        z0_norm = (self._selection["z"][0] - z_min) / depth_span
        z1_norm = (self._selection["z"][1] - z_min) / depth_span
        self._side_view.set_selection_norm(z0_norm, z1_norm, y0_norm, y1_norm)

    def _handle_front_selection(self, x0: float, x1: float, y0: float, y1: float) -> None:
        if not self._projection_ready:
            return
        self._updating_from_view = True
        width = max(self._frame_width - 1, 1)
        self._selection["x"] = (x0 * width, x1 * width)
        height = max(self._frame_height - 1, 1)
        self._selection["y"] = (y0 * height, y1 * height)
        self._update_spinboxes_from_selection()
        self._updating_from_view = False
        self._enqueue_measurement_from_selection()

    def _handle_side_selection(self, x0: float, x1: float, y0: float, y1: float) -> None:
        if not self._projection_ready:
            return
        self._updating_from_view = True
        height = max(self._frame_height - 1, 1)
        z_min, z_max = self._depth_range_mm
        depth_span = max(z_max - z_min, 1.0)
        self._selection["y"] = (y0 * height, y1 * height)
        self._selection["z"] = (z_min + x0 * depth_span, z_min + x1 * depth_span)
        self._update_spinboxes_from_selection()
        self._updating_from_view = False
        self._enqueue_measurement_from_selection()

    def _handle_width_spin_change(self, minimum: float, maximum: float) -> None:
        if self._updating_from_spin or not self._projection_ready:
            return
        self._selection["x"] = (minimum, maximum)
        self._update_projection_views_from_selection()

    def _handle_height_spin_change(self, minimum: float, maximum: float) -> None:
        if self._updating_from_spin or not self._projection_ready:
            return
        self._selection["y"] = (minimum, maximum)
        self._update_projection_views_from_selection()

    def _handle_depth_spin_change(self, minimum: float, maximum: float) -> None:
        if self._updating_from_spin or not self._projection_ready:
            return
        self._selection["z"] = (minimum, maximum)
        self._update_projection_views_from_selection()

    def _enqueue_measurement_from_selection(self) -> None:
        if not (self._captured_frame is not None and self._intrinsics and self._projection_ready):
            return
        x0, x1 = self._selection["x"]
        y0, y1 = self._selection["y"]
        z0, z1 = self._selection["z"]
        if x1 - x0 < 2 or y1 - y0 < 2 or z1 - z0 < 1:
            return
        params: Dict[str, object] = {
            "frame": self._captured_frame,
            "x0": int(np.clip(x0, 0, self._frame_width - 1)),
            "x1": int(np.clip(x1, 1, self._frame_width)) + 1,
            "y0": int(np.clip(y0, 0, self._frame_height - 1)),
            "y1": int(np.clip(y1, 1, self._frame_height)) + 1,
            "z_min_mm": int(z0),
            "z_max_mm": int(z1),
            "intrinsics": dict(self._intrinsics),
            "depth_scale": self._depth_scale_value,
            "capture_id": self._active_capture_id,
            "color_frame": self._captured_color_frame.copy()
            if isinstance(self._captured_color_frame, np.ndarray)
            else None,
        }
        self._dimension_label.setText("Calculating box dimensions…")
        self._save_button.setEnabled(False)
        self._enqueue_measurement(params)

    def _enqueue_measurement(self, params: Dict[str, object]) -> None:
        if self._measurement_task_active:
            self._pending_measurement = params
            return
        self._start_measurement_task(params)

    def _start_measurement_task(self, params: Dict[str, object]) -> None:
        self._measurement_task_active = True
        task = MeasurementTask(params)
        task.signals.finished.connect(self._on_measurement_finished)
        task.signals.failed.connect(self._on_measurement_failed)
        self._thread_pool.start(task)

    def _on_measurement_finished(self, result: Dict[str, object]) -> None:
        self._measurement_task_active = False
        capture_id = int(result["capture_id"])
        if capture_id != self._active_capture_id:
            self._maybe_run_pending_measurement()
            return

        overlay_rect = result["overlay_rect"]
        rect = QtCore.QRect(*overlay_rect)
        self._depth_view.set_overlay_rect(rect)

        # PCA dimensions are sorted: Length (0) > Width (1) > Height (2)
        # We map them to intuitive names based on magnitude.
        length_m = float(result["length_m"])
        width_m = float(result["width_m"])
        height_m = float(result["height_m"])
        avg_depth = float(result["avg_depth_m"])
        point_count = int(result["point_count"])

        self._dimension_label.setText(
            "Object dimensions (PCA-based):\n"
            f"• Longest:  {length_m * 1000:.1f} mm\n"
            f"• Middle:   {width_m * 1000:.1f} mm\n"
            f"• Shortest: {height_m * 1000:.1f} mm\n"
            f"(avg distance {avg_depth * 1000:.1f} mm from {point_count} pts)"
        )

        self._point_cloud.update_point_cloud(
            result["points_display"],
            result.get("colors_display"),
            result["obb_corners"],
        )
        self._last_measurement_result = result
        self._save_button.setEnabled(True)
        self._maybe_run_pending_measurement()

    def _on_measurement_failed(self, message: str, capture_id: int) -> None:
        self._measurement_task_active = False
        if capture_id != self._active_capture_id:
            self._maybe_run_pending_measurement()
            return
        self._dimension_label.setText(message)
        self._point_cloud.clear(message)
        self._depth_view.set_overlay_rect(None)
        self._last_measurement_result = None
        self._save_button.setEnabled(False)
        self._maybe_run_pending_measurement()

    def _maybe_run_pending_measurement(self) -> None:
        if (
            self._pending_measurement
            and self._pending_measurement.get("capture_id") == self._active_capture_id
        ):
            params = self._pending_measurement
            self._pending_measurement = None
            self._start_measurement_task(params)
        else:
            self._pending_measurement = None

    def _resume_live_view(self) -> None:
        self._active_capture_id += 1
        self._pending_measurement = None
        self._captured_frame = None
        self._captured_color_frame = None
        self._projection_ready = False
        self._front_view.clear()
        self._side_view.clear()
        self._front_view.setEnabled(False)
        self._side_view.setEnabled(False)
        self._width_range.setEnabled(False)
        self._height_range.setEnabled(False)
        self._depth_range.setEnabled(False)
        self._depth_view.resume_live()
        self._depth_view.set_overlay_rect(None)
        self._dimension_label.setText("Capture a frame to measure dimensions.")
        self._point_cloud.clear()
        self._resume_button.setEnabled(False)
        if self._is_streaming_active():
            self._capture_button.setEnabled(True)
        self._save_button.setEnabled(False)
        self._last_color_frame = None
        self._last_measurement_result = None

    def _is_streaming_active(self) -> bool:
        return not self._start_button.isEnabled()

    def _is_frozen_view(self) -> bool:
        return self._captured_frame is not None

    def _save_outputs(self) -> None:
        if self._captured_frame is None:
            QtWidgets.QMessageBox.information(
                self,
                "Save outputs",
                "Capture a snapshot before saving.",
            )
            return
        if self._last_measurement_result is None:
            QtWidgets.QMessageBox.information(
                self,
                "Save outputs",
                "Complete a measurement before saving.",
            )
            return

        try:
            target_dir = self._allocate_output_dir()
            target_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Save outputs",
                f"Unable to create output directory: {exc}",
            )
            return

        try:
            depth_raw = np.require(self._captured_frame, np.uint16, ["C"])
            np.save(target_dir / "depth_raw.npy", depth_raw)
            self._write_png(target_dir / "depth_raw.png", depth_raw)

            depth_color = self._colorize_frame_for_projection(depth_raw)
            self._write_png(target_dir / "depth_view.png", depth_color)

            color_source = self._captured_color_frame
            if color_source is None or color_source.shape[:2] != depth_raw.shape:
                color_source = self._last_color_frame
            if color_source is not None and color_source.shape[:2] == depth_raw.shape:
                rgb_image = np.require(color_source, np.uint8, ["C"])
                rgb_note = "color"
            else:
                rgb_image = depth_color
                rgb_note = "depth-colored"
            self._write_png(target_dir / "rgb_view.png", rgb_image)

            points = np.asarray(self._last_measurement_result["points_full"], dtype=np.float32)
            colors = self._last_measurement_result.get("colors_full")
            if isinstance(colors, np.ndarray):
                colors = np.asarray(colors, dtype=np.uint8)
            else:
                colors = None
            self._write_ply(target_dir / "filtered_points.ply", points, colors)

            metadata = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "dimensions_mm": {
                    "longest": float(self._last_measurement_result["length_m"]) * 1000.0,
                    "middle": float(self._last_measurement_result["width_m"]) * 1000.0,
                    "shortest": float(self._last_measurement_result["height_m"]) * 1000.0,
                },
                "avg_depth_mm": float(self._last_measurement_result["avg_depth_m"]) * 1000.0,
                "point_count": int(self._last_measurement_result["point_count"]),
                "selection_pixels": {
                    axis: [float(v[0]), float(v[1])] for axis, v in self._selection.items()
                },
                "depth_ruler_m": self._max_interest_depth_m,
                "rgb_source": rgb_note,
            }
            (target_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Save outputs",
                f"Failed to export files: {exc}",
            )
            return

        QtWidgets.QMessageBox.information(
            self,
            "Save outputs",
            f"Saved depth, RGB, and PLY files to:\n{target_dir}",
        )

    def _allocate_output_dir(self) -> Path:
        self._output_root.mkdir(exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m-%d")
        candidate = self._output_root / date_str
        if not candidate.exists():
            return candidate
        index = 2
        while True:
            candidate = self._output_root / f"{date_str}-{index}"
            if not candidate.exists():
                return candidate
            index += 1

    def _write_png(self, path: Path, image: np.ndarray) -> None:
        if image.ndim == 2:
            if image.dtype == np.uint16:
                buffer = np.require(image, np.uint16, ["C"])
                height, width = buffer.shape
                bytes_per_line = width * 2
                qimage = QtGui.QImage(
                    buffer.data,
                    width,
                    height,
                    bytes_per_line,
                    QtGui.QImage.Format_Grayscale16,
                )
            else:
                buffer = np.require(image, np.uint8, ["C"])
                height, width = buffer.shape
                bytes_per_line = width
                qimage = QtGui.QImage(
                    buffer.data,
                    width,
                    height,
                    bytes_per_line,
                    QtGui.QImage.Format_Grayscale8,
                )
        elif image.ndim == 3:
            buffer = np.require(image, np.uint8, ["C"])
            height, width, channels = buffer.shape
            if channels == 3:
                bytes_per_line = width * 3
                fmt = QtGui.QImage.Format_RGB888
            elif channels == 4:
                bytes_per_line = width * 4
                fmt = QtGui.QImage.Format_RGBA8888
            else:
                raise ValueError("Unsupported channel count for PNG export.")
            qimage = QtGui.QImage(buffer.data, width, height, bytes_per_line, fmt)
        else:
            raise ValueError("Unsupported image shape for PNG export.")

        qimage.copy().save(str(path))

    def _write_ply(self, path: Path, points: np.ndarray, colors: Optional[np.ndarray] = None) -> None:
        points = np.asarray(points, dtype=np.float32)
        use_color = colors is not None and isinstance(colors, np.ndarray) and colors.shape[0] == points.shape[0]
        if use_color:
            color_data = np.clip(colors[:, :3].astype(np.int16), 0, 255)
        header = (
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {points.shape[0]}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
        )
        if use_color:
            header += (
                "property uchar red\n"
                "property uchar green\n"
                "property uchar blue\n"
            )
        header += "end_header\n"

        with path.open("w", encoding="utf-8") as fh:
            fh.write(header)
            if use_color:
                for (x, y, z), (r, g, b) in zip(points, color_data):
                    fh.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
            else:
                np.savetxt(fh, points, fmt="%.6f %.6f %.6f")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealSense Quick Measure UI.")
    parser.add_argument(
        "--advanced-config",
        metavar="PATH",
        help=(
            "Path to a RealSense advanced-mode JSON file exported from RealSense Viewer "
            "to enforce precision measurement parameters."
        ),
    )
    args, unknown = parser.parse_known_args()
    sys.argv[:] = [sys.argv[0], *unknown]
    return args


def main() -> None:
    args = _parse_args()
    config_path = Path(args.advanced_config).expanduser() if args.advanced_config else None

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow(advanced_config_path=config_path)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
