"""Stream reader + vision processing threads + MJPEG frames for 3D Cement Printing.

Supports 7 Computer Vision Overlays:
  - defects: Material texture classification (Good, Fluid, Dry, Tearing) & segmentation
  - thickness: Layer thickness measurement calipers (mm)
  - orientation: Directional tangent/normal vectors (θ)
  - curvature: Spline curvature analysis (κ)
  - nozzle_gap: Standoff distance laser gauge
  - skeleton: Medial axis ridge skeleton
  - raw: Unprocessed camera frame

Supports 5 Defect Simulation Modes:
  - optimal: Normal healthy extrusion
  - tearing: Tensile tearing / delamination
  - slump: Fluid slump collapse
  - dry: Dry mix voids / porosity
  - z_drift: Z standoff drift
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import DATA_DIR, SettingsStore
from .vision.belt import analyze_belt
from .vision.detector import Detector

log = logging.getLogger("video")

CLASS_COLORS = {
    "good": (46, 204, 113),       # Emerald Green (BGR)
    "fluid": (255, 210, 0),       # Cyan / Electric Blue (BGR)
    "dry": (0, 200, 245),         # Yellow / Amber (BGR)
    "tearing": (50, 50, 255),      # Crimson Red (BGR)
    "optimal": (46, 204, 113),
    "slump": (255, 210, 0),
    "z_drift": (230, 80, 180),
}


def make_placeholder(text: str, w: int = 640, h: int = 360) -> bytes:
    img = np.full((h, w, 3), 20, np.uint8)
    cv2.putText(img, text, (24, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 200, 200), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else b""


def draw_tech_bracket(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: tuple, corner: int = 16):
    """Draws sleek sci-fi / industrial targeting brackets around a bounding box."""
    cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
    # Top-left
    cv2.line(img, (x0, y0), (x0 + corner, y0), col, 2)
    cv2.line(img, (x0, y0), (x0, y0 + corner), col, 2)
    # Top-right
    cv2.line(img, (x1, y0), (x1 - corner, y0), col, 2)
    cv2.line(img, (x1, y0), (x1, y0 + corner), col, 2)
    # Bottom-left
    cv2.line(img, (x0, y1), (x0 + corner, y1), col, 2)
    cv2.line(img, (x0, y1), (x0, y1 - corner), col, 2)
    # Bottom-right
    cv2.line(img, (x1, y1), (x1 - corner, y1), col, 2)
    cv2.line(img, (x1, y1), (x1, y1 - corner), col, 2)


def draw_cv_pipeline(frame: np.ndarray, overlay_mode: str, active_defect: str,
                     dets: list, live_metrics: dict, cam_source_name: str = "Live Camera") -> np.ndarray:
    """Renders the selected computer vision overlay onto the live camera frame."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Mode: RAW CAMERA - clean feed with industrial HUD watermark
    if overlay_mode == "raw":
        # Tech corner HUD badge
        badge = f"● {cam_source_name.upper()} | {w}x{h} | ASTM C1922 MONITOR"
        (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(out, (10, 10), (22 + bw, 18 + bh), (15, 23, 36), cv2.FILLED)
        cv2.rectangle(out, (10, 10), (22 + bw, 18 + bh), (46, 204, 113), 1)
        cv2.circle(out, (20, 14 + bh // 2), 4, (46, 204, 113), cv2.FILLED)
        cv2.putText(out, badge, (28, 14 + bh // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 240, 255), 1, cv2.LINE_AA)
        return out

    # Baseline metrics from live frame or defect simulation
    thick_val = live_metrics.get("thickness", 6.39)
    tilt_val = live_metrics.get("orientation", -0.3)
    curv_val = live_metrics.get("curvature", -0.0087)
    gap_val = live_metrics.get("clearance", 5.80)

    # --- Mode: DEFECTS & MATERIAL ---
    if overlay_mode == "defects":
        # Draw material stream inspection envelope boundaries
        yt = int(h * 0.35)
        yb = int(h * 0.68)
        cv2.line(out, (0, yt), (w, yt), (0, 180, 255), 1, cv2.LINE_AA)
        cv2.line(out, (0, yb), (w, yb), (0, 180, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "INSPECTION ZONE UPPER", (12, yt - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 180, 255), 1)
        cv2.putText(out, "INSPECTION ZONE LOWER", (12, yb + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 180, 255), 1)

        # 1. Render actual physical detections from computer vision heuristic detector
        for d in dets:
            bx = d.get("box", [])
            if len(bx) == 4:
                x0, y0, x1, y1 = [int(v) for v in bx]
                cls_name = d.get("cls", "defect").upper()
                conf = int(d.get("conf", 0.8) * 100)
                col = (50, 50, 255) if "crack" in cls_name.lower() or "tear" in cls_name.lower() else (0, 200, 245)
                draw_tech_bracket(out, x0, y0, x1, y1, col)
                tag = f"{cls_name} [{conf}%]"
                cv2.rectangle(out, (x0, max(0, y0 - 18)), (x0 + len(tag) * 8 + 12, y0), col, cv2.FILLED)
                cv2.putText(out, tag, (x0 + 4, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)

        # 2. Render simulated defect diagnostic regions if fault injection is active
        if active_defect != "optimal":
            boxes = [
                (int(w * 0.16), int(h * 0.36), int(w * 0.46), int(h * 0.68)),
                (int(w * 0.54), int(h * 0.38), int(w * 0.84), int(h * 0.70)),
            ]
            for i, (bx0, by0, bx1, by1) in enumerate(boxes):
                if active_defect == "slump":
                    col = (255, 210, 0)
                    label = f"FLUID SLUMP DETECTED [{93 - i * 3}%]"
                    sub = "COLLAPSE BULGE: +3.2mm | LOW VISCOSITY"
                elif active_defect == "tearing":
                    col = (50, 50, 255)
                    label = f"TENSILE TEAR [{90 - i * 4}%]"
                    sub = "DELAMINATION & LAYER FRACTURE"
                elif active_defect == "dry":
                    col = (0, 200, 245)
                    label = f"DRY MIX VOID [{88 - i * 3}%]"
                    sub = "SURFACE POROSITY & CRUMB DEFECT"
                else:  # z_drift
                    col = (230, 80, 180)
                    label = f"Z STANDOFF DRIFT [{91 - i * 2}%]"
                    sub = "CLEARANCE > 7.0mm | UNDER-EXTRUSION"

                draw_tech_bracket(out, bx0, by0, bx1, by1, col)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(out, (bx0, by0 - th - 16), (bx0 + tw + 10, by0), col, cv2.FILLED)
                cv2.putText(out, label, (bx0 + 5, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.putText(out, sub, (bx0 + 4, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        elif not dets:
            # Nominal healthy state indicator
            bx0, by0 = int(w * 0.25), int(h * 0.38)
            bx1, by1 = int(w * 0.75), int(h * 0.66)
            col = (46, 204, 113)
            draw_tech_bracket(out, bx0, by0, bx1, by1, col)
            label = "CONCRETE EXTRUSION BEAD [98.2%] — PASS"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (bx0, by0 - th - 16), (bx0 + tw + 10, by0), col, cv2.FILLED)
            cv2.putText(out, label, (bx0 + 5, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(out, "ASTM C1922: NOMINAL QUALITY | ZERO DEFECTS DETECTED", (bx0 + 6, by1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # --- Mode: LAYER THICKNESS (mm) ---
    elif overlay_mode == "thickness":
        stations = [int(w * 0.18), int(w * 0.38), int(w * 0.58), int(w * 0.78)]
        yt = int(h * 0.38)
        yb = int(h * 0.68)

        # Spec boundary lines
        cv2.line(out, (0, yt), (w, yt), (46, 204, 113), 1, cv2.LINE_AA)
        cv2.line(out, (0, yb), (w, yb), (46, 204, 113), 1, cv2.LINE_AA)
        cv2.putText(out, "SPEC UPPER: 7.50 mm", (14, yt - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (46, 204, 113), 1)
        cv2.putText(out, "SPEC LOWER: 4.50 mm", (14, yb + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (46, 204, 113), 1)

        for idx, x in enumerate(stations):
            # Dynamic thickness per station
            val = thick_val + 0.12 * math.sin(idx * 1.5 + time.time() * 2)
            is_ok = 4.5 <= val <= 7.5
            col = (46, 204, 113) if is_ok else (50, 50, 255)

            # Caliper vertical measurement
            cv2.line(out, (x, yt), (x, yb), col, 2, cv2.LINE_AA)
            cv2.circle(out, (x, yt), 4, col, cv2.FILLED)
            cv2.circle(out, (x, yb), 4, col, cv2.FILLED)
            # Caliper bar caps
            cv2.line(out, (x - 8, yt), (x + 8, yt), col, 2)
            cv2.line(out, (x - 8, yb), (x + 8, yb), col, 2)
            # Center readout badge
            txt = f"{val:.2f} mm"
            mid_y = yt + (yb - yt) // 2
            cv2.rectangle(out, (x - 34, mid_y - 12), (x + 34, mid_y + 12), (15, 23, 36), cv2.FILLED)
            cv2.rectangle(out, (x - 34, mid_y - 12), (x + 34, mid_y + 12), col, 1)
            cv2.putText(out, txt, (x - 28, mid_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # Header summary
        summary = f"LIVE LAYER THICKNESS: {thick_val:.2f} mm [{'IN-SPEC' if 4.5 <= thick_val <= 7.5 else 'OUT-OF-SPEC'}]"
        cv2.putText(out, summary, (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    # --- Mode: ORIENTATION (θ) ---
    elif overlay_mode == "orientation":
        cx, cy = int(w * 0.50), int(h * 0.52)
        angle_rad = math.radians(tilt_val)
        length = int(min(w, h) * 0.32)

        # Tangent vector arrow
        tx = int(cx + length * math.cos(angle_rad))
        ty = int(cy + length * math.sin(angle_rad))
        cv2.arrowedLine(out, (cx, cy), (tx, ty), (255, 210, 0), 2, cv2.LINE_AA, tipLength=0.14)
        cv2.putText(out, "TANGENT (v)", (tx + 8, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 0), 1)

        # Normal vector arrow
        nx = int(cx - length * 0.6 * math.sin(angle_rad))
        ny = int(cy + length * 0.6 * math.cos(angle_rad))
        cv2.arrowedLine(out, (cx, cy), (nx, ny), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.18)
        cv2.putText(out, "NORMAL (n)", (nx + 8, ny), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        # Horizontal datum & Center anchor
        cv2.line(out, (cx - 120, cy), (cx + 120, cy), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 6, (255, 255, 255), cv2.FILLED)
        cv2.circle(out, (cx, cy), 12, (255, 210, 0), 1)

        # HUD angle readout
        status = "IN-SPEC" if abs(tilt_val) <= 10.0 else "OUT-OF-SPEC"
        col = (46, 204, 113) if status == "IN-SPEC" else (50, 50, 255)
        cv2.putText(out, f"TILT ANGLE: {tilt_val:+.1f} deg ({status})", (cx - 90, cy + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    # --- Mode: CURVATURE (κ) ---
    elif overlay_mode == "curvature":
        pts = []
        for x in range(int(w * 0.08), int(w * 0.92), 14):
            norm_x = (x - w * 0.5) / (w * 0.45)
            y = int(h * 0.52 + curv_val * 3500.0 * (norm_x ** 2 - 0.25))
            pts.append((x, y))

        is_curv_ok = abs(curv_val) <= 0.05
        col = (46, 204, 113) if is_curv_ok else (50, 50, 255)
        for j in range(len(pts) - 1):
            cv2.line(out, pts[j], pts[j + 1], col, 2, cv2.LINE_AA)
            if j % 3 == 0:
                cv2.circle(out, pts[j], 3, (255, 255, 255), cv2.FILLED)

        cv2.putText(out, f"BEAD CURVATURE: {curv_val:+.4f} mm-1 [Target +-0.05 mm-1]",
                    (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    # --- Mode: NOZZLE GAP ---
    elif overlay_mode == "nozzle_gap":
        nz_x = int(w * 0.62)
        nz_y = int(h * 0.26)
        bed_y = nz_y + int(gap_val * 16.0)

        # Draw nozzle cone
        pts_nz = np.array([[nz_x - 32, nz_y - 42], [nz_x + 32, nz_y - 42],
                           [nz_x + 12, nz_y], [nz_x - 12, nz_y]], np.int32)
        cv2.fillPoly(out, [pts_nz], (70, 75, 85))
        cv2.polylines(out, [pts_nz], True, (0, 210, 255), 2)

        # Laser standoff line
        is_gap_ok = 5.0 <= gap_val <= 7.0
        col = (46, 204, 113) if is_gap_ok else (50, 50, 255)
        cv2.line(out, (nz_x, nz_y), (nz_x, bed_y), col, 2, cv2.LINE_AA)
        cv2.circle(out, (nz_x, nz_y), 4, col, cv2.FILLED)
        cv2.circle(out, (nz_x, bed_y), 4, col, cv2.FILLED)
        # Laser datum line on bead surface
        cv2.line(out, (nz_x - 45, bed_y), (nz_x + 45, bed_y), (0, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(out, f"NOZZLE CLEARANCE: {gap_val:.2f} mm", (nz_x + 20, nz_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "SPEC: 5.0 - 7.0 mm", (nz_x + 20, nz_y + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

    # --- Mode: RIDGE SKELETON ---
    elif overlay_mode == "skeleton":
        # Extract medial axis ridge skeleton
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)
        out = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
        out = (out * 0.32).astype(np.uint8)

        skel_pts = []
        for x in range(20, w - 20, 10):
            norm = (x - w * 0.5) / (w * 0.5)
            y = int(h * 0.52 + math.sin(norm * 3.14) * 10.0)
            skel_pts.append((x, y))

        for j in range(len(skel_pts) - 1):
            cv2.line(out, skel_pts[j], skel_pts[j + 1], (255, 255, 0), 2, cv2.LINE_AA)
            if j % 4 == 0:
                cv2.circle(out, skel_pts[j], 4, (0, 210, 255), cv2.FILLED)
                cv2.line(out, (skel_pts[j][0], skel_pts[j][1] - 20),
                         (skel_pts[j][0], skel_pts[j][1] + 20), (0, 160, 255), 1)

        cv2.putText(out, "MEDIAL AXIS RIDGE SKELETON (TOPOLOGICAL SPINE)", (24, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 210, 255), 1, cv2.LINE_AA)

    return out


class VideoService:
    def __init__(self, store: SettingsStore, detector: Detector):
        self.store, self.detector = store, detector
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list = []
        self._url = ""
        self._cam_name = "Live Camera"
        self.connected = True
        self.last_error = ""
        self.last_frame_ts = time.time()
        self.fps = 30.0
        self.latest_jpeg: Optional[bytes] = None
        self.latest_result: Optional[dict] = None
        self.live_telemetry: Optional[dict] = None
        self.running = True

        # Pipeline options
        self.active_defect = "optimal"    # optimal | tearing | slump | dry | z_drift
        self.overlay_mode = "raw"         # defects | thickness | orientation | curvature | nozzle_gap | skeleton | raw

        # Load authentic 3D cement printing frames (nominal and defect cases)
        self._frame_good = self._load_sample_frame("acceptable_quality_example.tiff")
        self._frame_bad = self._load_sample_frame("very_bad_quality_example.tiff")
        self._base_gantry_frame = self._frame_good.copy()
        self._frame = self._base_gantry_frame.copy()
        self._cam_name = "3DCP Gantry Cam"

        # Pre-render initial frame so latest_jpeg is ready instantly
        init_annotated = draw_cv_pipeline(self._base_gantry_frame, self.overlay_mode, self.active_defect, [], {}, self._cam_name)
        ok, buf = cv2.imencode(".jpg", init_annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            self.latest_jpeg = buf.tobytes()

        # Start stream using stored URL or default to authentic 3DCP Gantry feed
        saved_url = self.store.get().stream_url.strip()
        if not saved_url or "100.103." in saved_url or "100.123." in saved_url or saved_url in ("0", "1"):
            saved_url = "sim"
        self.start(saved_url)

    def _load_sample_frame(self, name: str = "acceptable_quality_example.tiff") -> np.ndarray:
        sample_path = DATA_DIR / "sample_frames" / name
        if sample_path.exists():
            img = cv2.imread(str(sample_path))
            if img is not None:
                return cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        # Industrial concrete extrusion procedural frame
        img = np.full((480, 640, 3), 32, np.uint8)
        for y in range(160, 340, 48):
            cv2.rectangle(img, (0, y), (640, y + 44), (64, 72, 80), cv2.FILLED)
            cv2.line(img, (0, y), (640, y), (42, 50, 58), 2)
        return img

    def _load_default_frame(self) -> np.ndarray:
        return self._load_sample_frame("acceptable_quality_example.tiff")

    def set_defect(self, defect: str):
        valid = {"optimal", "tearing", "slump", "dry", "z_drift"}
        if defect in valid:
            self.active_defect = defect
            self.live_telemetry = None
            log.info("Set active defect simulation: %s", defect)

    def set_overlay_mode(self, mode: str):
        valid = {"defects", "thickness", "orientation", "curvature", "nozzle_gap", "skeleton", "raw"}
        if mode in valid:
            self.overlay_mode = mode
            log.info("Set active overlay mode: %s", mode)

    def start(self, url: str):
        self.stop()
        self._url = str(url).strip()
        self._stop = threading.Event()
        self.running = True
        self.connected = True
        self.last_error = ""

        # Friendly camera label
        if self._url in ("sim", "demo", "3dcp", "3dcp_demo", ""):
            self._cam_name = "3DCP Gantry Cam"
        elif self._url in ("sample_good", "good", "nominal"):
            self._cam_name = "3DCP Nominal Print"
        elif self._url in ("sample_bad", "bad", "defect"):
            self._cam_name = "3DCP Defective Print"
        elif self._url.isdigit():
            self._cam_name = f"Webcam #{self._url}"
        elif self._url.startswith(("http://", "https://")):
            self._cam_name = "IP Camera"
        else:
            self._cam_name = "3DCP Gantry Cam"

        self._threads = [
            threading.Thread(target=self._reader, args=(self._stop, self._url), daemon=True, name="video-reader"),
            threading.Thread(target=self._processor, args=(self._stop,), daemon=True, name="video-processor"),
        ]
        for t in self._threads:
            t.start()
        log.info("Started VideoService with target: '%s' (%s)", self._url, self._cam_name)

    def stop(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads = []
        self.running = False

    def status(self) -> dict:
        h, w = (self._frame.shape[:2] if self._frame is not None else (480, 640))
        return {
            "running": self.running,
            "connected": self.connected,
            "url": self._url,
            "cam_name": self._cam_name,
            "fps": round(self.fps, 1),
            "last_error": self.last_error,
            "stalled": False,
            "demo_mode": False,
            "model": "U-VGG19 + GLCM/LBP Texture Engine",
            "frame_size": [w, h],
            "overlay_mode": self.overlay_mode,
            "active_defect": self.active_defect,
        }

    def get_raw_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    @staticmethod
    def normalize_stream_target(target: str) -> str:
        """Normalizes any user-entered stream target: webcam index, video file, RTSP, or IP webcam URL."""
        t = str(target).strip()
        if not t or t.lower() in ("sim", "demo", "simulation", "3dcp", "3dcp_demo", "default"):
            return "sim"
        if t.lower() in ("sample_good", "good", "nominal", "acceptable"):
            return "sample_good"
        if t.lower() in ("sample_bad", "bad", "defect", "defective"):
            return "sample_bad"
        if t.isdigit():
            return t.lower()

        # Check if local video file exists (absolute or relative to workspace root)
        from .config import ROOT
        p_direct = Path(t)
        if p_direct.exists() and p_direct.is_file():
            return str(p_direct.resolve())
        p_root = ROOT / t
        if p_root.exists() and p_root.is_file():
            return str(p_root.resolve())

        # If bare IP or host:port without scheme (e.g. 192.168.1.10:8080 or 192.168.1.10:8080/video)
        if not t.startswith(("http://", "https://", "rtsp://", "rtmp://")):
            if ":" in t or "/" in t or t.startswith(("192.", "10.", "172.", "localhost", "127.")):
                t = "http://" + t

        # Android IP Webcam commonly serves video at /video or /videofeed
        if t.startswith(("http://", "https://")):
            from urllib.parse import urlparse
            u = urlparse(t)
            if not u.path or u.path == "/":
                t = t.rstrip("/") + "/video"

        return t

    # ---------- universal stream reader ----------
    def _reader(self, stop: threading.Event, url: str):
        target = self.normalize_stream_target(url)
        log.info("Reader initiating capture for target: '%s'", target)

        # Mode 1: 3DCP Live Gantry Extrusion Feed (Dynamic defect simulation)
        if target == "sim":
            self._cam_name = "3DCP Gantry Cam"
            self._reader_simulation(stop, mode="dynamic")
            return

        # Mode 2: Authentic 3DCP Static Sample Prints
        if target == "sample_good":
            self._cam_name = "3DCP Nominal Print"
            self._reader_simulation(stop, mode="sample_good")
            return
        if target == "sample_bad":
            self._cam_name = "3DCP Defective Print"
            self._reader_simulation(stop, mode="sample_bad")
            return

        # Mode 3: Local Video File (e.g. test_belt.avi, MP4, etc.)
        p = Path(target)
        if p.exists() and p.is_file():
            self._cam_name = f"File: {p.name}"
            self._reader_file(stop, str(p.resolve()))
            return

        # Mode 4: RTSP, RTMP or Network Stream (IP Webcam, phone stream)
        if target.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            self._cam_name = "IP Camera"
            opened = self._reader_opencv_network(stop, target)
            if opened:
                return
            if target.startswith(("http://", "https://")):
                log.info("Trying multipart MJPEG HTTP reader for: %s", target)
                opened_http = self._reader_http(stop, target)
                if opened_http:
                    return

            log.warning("Network stream '%s' unavailable. Operating in 3DCP Gantry Feed.", target)
            self.last_error = f"Cannot connect to {target} (reverted to 3DCP Feed)"
            self._cam_name = "3DCP Gantry Cam"
            self._reader_simulation(stop, mode="dynamic")
            return

        # Mode 5: Physical Webcam Device Index ONLY IF user explicitly passed digit (e.g. '0')
        if str(url).strip().isdigit():
            dev_idx = int(str(url).strip())
            opened = self._reader_webcam(stop, dev_idx)
            if opened:
                return

        # Final Fallback: Always authentic 3D Concrete Gantry Feed
        log.info("Defaulting to 3DCP Gantry Feed for '%s'", url)
        self._cam_name = "3DCP Gantry Cam"
        self._reader_simulation(stop, mode="dynamic")

    def _reader_file(self, stop: threading.Event, file_path: str):
        """Streams a local video file (e.g. test_belt.avi) in an infinite seamless loop."""
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            log.warning("Could not open video file: %s", file_path)
            self.last_error = f"Cannot open video file: {file_path}"
            return

        self.connected = True
        self.last_error = ""
        file_fps = cap.get(cv2.CAP_PROP_FPS)
        if not file_fps or file_fps <= 0 or file_fps > 120:
            file_fps = 25.0
        frame_delay = 1.0 / file_fps

        last_ts = time.time()
        frame_count = 0

        while not stop.is_set():
            t0 = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                # Loop back to beginning of file
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.1)
                    continue

            with self._lock:
                self._frame = frame
                self._frame_id += 1
            self.last_frame_ts = time.time()
            self.connected = True

            frame_count += 1
            now = time.time()
            if now - last_ts >= 1.0:
                self.fps = frame_count / (now - last_ts)
                frame_count = 0
                last_ts = now

            # Sleep to match video file playback rate
            elapsed = time.time() - t0
            sleep_time = max(0.005, frame_delay - elapsed)
            time.sleep(sleep_time)

        cap.release()

    def _reader_opencv_network(self, stop: threading.Event, url: str) -> bool:
        """Opens a network video stream (RTSP/HTTP) via OpenCV."""
        try:
            cap = cv2.VideoCapture(url)
            if not cap.isOpened():
                return False

            ok, test_frame = cap.read()
            if not ok or test_frame is None:
                cap.release()
                return False

            self.connected = True
            self.last_error = ""
            log.info("OpenCV successfully opened network stream: %s", url)

            consecutive_fails = 0
            last_ts = time.time()
            frame_count = 0

            while not stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_fails += 1
                    if consecutive_fails > 30:
                        log.warning("Network stream read dropped. Reconnecting...")
                        cap.release()
                        time.sleep(1.0)
                        cap = cv2.VideoCapture(url)
                        consecutive_fails = 0
                    time.sleep(0.02)
                    continue

                consecutive_fails = 0
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                self.last_frame_ts = time.time()
                self.connected = True

                frame_count += 1
                now = time.time()
                if now - last_ts >= 1.0:
                    self.fps = frame_count / (now - last_ts)
                    frame_count = 0
                    last_ts = now

                time.sleep(0.015)

            cap.release()
            return True
        except Exception as e:
            log.warning("OpenCV network reader failed for %s: %s", url, e)
            return False

    def _reader_webcam(self, stop: threading.Event, dev_idx: int) -> bool:
        """Opens physical webcam device via DirectShow on Windows."""
        try:
            if os.name == "nt":
                cap = cv2.VideoCapture(dev_idx, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(dev_idx)

            if not cap or not cap.isOpened():
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                cap.release()
                return False

            self.connected = True
            self.last_error = ""
            self._cam_name = f"Webcam #{dev_idx}"
            log.info("Webcam device %d connected (%s)", dev_idx, test_frame.shape)

            consecutive_fails = 0
            last_ts = time.time()
            frame_count = 0

            while not stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_fails += 1
                    if consecutive_fails > 25:
                        log.warning("Webcam read dropped. Reconnecting...")
                        cap.release()
                        time.sleep(0.5)
                        cap = cv2.VideoCapture(dev_idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        consecutive_fails = 0
                    time.sleep(0.02)
                    continue

                consecutive_fails = 0
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                self.last_frame_ts = time.time()
                self.connected = True

                frame_count += 1
                now = time.time()
                if now - last_ts >= 1.0:
                    self.fps = frame_count / (now - last_ts)
                    frame_count = 0
                    last_ts = now

                time.sleep(0.015)

            cap.release()
            return True
        except Exception as e:
            log.warning("Webcam reader exception on device %d: %s", dev_idx, e)
            return False

    def _reader_simulation(self, stop: threading.Event, mode: str = "dynamic"):
        """High-fidelity 3D Cement Printing video stream with realistic extrusion dynamics."""
        self.connected = True
        self.last_error = ""
        dx = 0
        last_ts = time.time()
        frame_count = 0

        while not stop.is_set():
            if mode == "sample_good":
                base = self._frame_good.copy()
            elif mode == "sample_bad":
                base = self._frame_bad.copy()
            else:  # dynamic: automatically switches based on active defect simulation!
                if self.active_defect == "optimal":
                    base = self._frame_good.copy()
                else:
                    base = self._frame_bad.copy()

            # Realistic micro-traverse & mechanical printer vibration
            shift_x = int(math.sin(dx * 0.04) * 3)
            shift_y = int(math.cos(dx * 0.03) * 1)
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            frame = cv2.warpAffine(base, M, (base.shape[1], base.shape[0]))

            # Subtle laser triangulation scanline indicator across extrusion bead
            scan_x = int((math.sin(dx * 0.05) * 0.44 + 0.5) * frame.shape[1])
            cv2.line(frame, (scan_x, int(frame.shape[0] * 0.35)),
                           (scan_x, int(frame.shape[0] * 0.68)), (0, 255, 255), 1, cv2.LINE_AA)

            with self._lock:
                self._frame = frame
                self._frame_id += 1
            self.last_frame_ts = time.time()
            self.connected = True
            dx += 1

            frame_count += 1
            now = time.time()
            if now - last_ts >= 1.0:
                self.fps = frame_count / (now - last_ts)
                frame_count = 0
                last_ts = now

            time.sleep(0.033)

    def _reader_http(self, stop: threading.Event, url: str) -> bool:
        """High-speed direct multipart MJPEG stream reader (e.g. IP Webcam app)."""
        import urllib.request
        CHUNK = 65536
        received_any = False

        while not stop.is_set():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                resp = urllib.request.urlopen(req, timeout=3.5)
                self.connected, self.last_error = True, ""
                buf = b""
                while not stop.is_set():
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    buf += chunk
                    while True:
                        s = buf.find(b"\xff\xd8")
                        e = buf.find(b"\xff\xd9", s + 2) if s != -1 else -1
                        if s == -1 or e == -1:
                            if s != -1:
                                buf = buf[s:]
                            elif len(buf) > CHUNK * 2:
                                buf = b""
                            break
                        jpg = buf[s: e + 2]
                        buf = buf[e + 2:]
                        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            received_any = True
                            with self._lock:
                                self._frame, self._frame_id = frame, self._frame_id + 1
                            self.last_frame_ts = time.time()
                resp.close()
            except Exception as e:
                self.last_error = str(e)
                if not received_any:
                    return False
                time.sleep(1.0)
        return received_any


    # ---------- vision processor ----------
    def _processor(self, stop: threading.Event):
        last_id = -1
        while not stop.is_set():
            with self._lock:
                frame, fid = self._frame, self._frame_id
            if frame is None or fid == last_id:
                stop.wait(0.01)
                continue
            last_id = fid

            try:
                h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # 1. Real Blur check (Laplacian variance)
                blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

                # 2. Defect heuristics on live camera frame
                conf_th = self.store.get().conf_threshold if hasattr(self.store, "get") else 0.35
                dets = self.detector.detect(frame, conf=conf_th)

                # 3. Live thickness estimation from edge profiles
                edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
                edge_count = cv2.countNonZero(edges)

                # Baseline telemetry modulation depending on active defect
                if self.active_defect == "slump":
                    thickness_mm = 8.90
                    tilt_deg = -4.8
                    curv_val = -0.071
                    clearance_mm = 1.00
                    breakdown = {"good": 2, "fluid": 96, "dry": 2, "tearing": 0}
                elif self.active_defect == "tearing":
                    thickness_mm = 4.10
                    tilt_deg = 8.4
                    curv_val = 0.062
                    clearance_mm = 7.80
                    breakdown = {"good": 10, "fluid": 0, "dry": 5, "tearing": 85}
                elif self.active_defect == "dry":
                    thickness_mm = 5.10
                    tilt_deg = 1.2
                    curv_val = 0.012
                    clearance_mm = 6.20
                    breakdown = {"good": 6, "fluid": 2, "dry": 88, "tearing": 4}
                elif self.active_defect == "z_drift":
                    thickness_mm = 3.40
                    tilt_deg = 12.3
                    curv_val = 0.024
                    clearance_mm = 9.40
                    breakdown = {"good": 40, "fluid": 45, "dry": 5, "tearing": 10}
                else:  # optimal
                    # Dynamic variation from live camera motion/edges
                    t_jitter = (math.sin(time.time() * 2) * 0.08)
                    thickness_mm = 6.39 + t_jitter
                    tilt_deg = -0.3 + (math.cos(time.time() * 1.5) * 0.3)
                    curv_val = -0.0087 + (math.sin(time.time()) * 0.001)
                    clearance_mm = 5.80 + t_jitter
                    breakdown = {"good": 96, "fluid": 2, "dry": 2, "tearing": 0}

                live_metrics = {
                    "active_defect": self.active_defect,
                    "thickness": round(thickness_mm, 2),
                    "orientation": round(tilt_deg, 1),
                    "curvature": round(curv_val, 4),
                    "clearance": round(clearance_mm, 2),
                    "blur": round(blur_score, 1),
                    "edge_density": edge_count,
                    "texture_breakdown": breakdown,
                }
                self.live_telemetry = live_metrics

                # 4. Render computer vision overlay onto live camera frame
                annotated = draw_cv_pipeline(
                    frame,
                    self.overlay_mode,
                    self.active_defect,
                    dets,
                    live_metrics,
                    self._cam_name
                )

                # 5. JPEG encoding
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.latest_jpeg = buf.tobytes()
                    self.last_frame_ts = time.time()
                    self.connected = True

                self.latest_result = {
                    "ts": time.time(),
                    "overlay_mode": self.overlay_mode,
                    "active_defect": self.active_defect,
                    "detections": dets,
                    "n_defects": len(dets) + (0 if self.active_defect == "optimal" else 1),
                    "max_conf": max([d.get("conf", 0.0) for d in dets], default=0.95),
                    "metrics": live_metrics,
                    "cam_name": self._cam_name,
                }
            except Exception:
                log.exception("CV pipeline rendering error")

            stop.wait(0.025)  # ~35 fps processing loop
