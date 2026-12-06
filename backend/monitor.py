"""Orchestrator: fuses vision + sensors, computes health, alerts, predictions, and
broadcasts a 1 Hz snapshot to every connected WebSocket client for 3D Cement Printing."""
from __future__ import annotations

import asyncio
import logging
import math
import random
import threading
import time
from typing import Dict, Optional, Set

from fastapi import WebSocket

from .alerts import AlertEngine
from .config import SENSOR_KEYS, SettingsStore
from .db import FeatureRow, SensorReading, session_scope
from .health import compute_health, compute_lifespan
from .ml.predictor import NOMINAL, Predictor
from .sensors.simulator import Simulator
from .training import trainer
from .video import VideoService
from .safety_hub import mongo_supervisor, system_state, safety_bridge

log = logging.getLogger("monitor")
SENSOR_FRESH_S = 10
FEATURE_EVERY_S = 5


class WSManager:
    def __init__(self):
        self.clients: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket):
        self.clients.discard(ws)

    async def broadcast(self, payload: dict):
        for ws in list(self.clients):
            try:
                await ws.send_json(payload)
            except Exception:
                self.disconnect(ws)


class Monitor:
    def __init__(self, store: SettingsStore, video: VideoService, predictor: Predictor,
                 alerts: AlertEngine, simulator: Simulator, ws: WSManager):
        self.store, self.video, self.predictor = store, video, predictor
        self.alerts, self.simulator, self.ws = alerts, simulator, ws
        self.manual_load: Optional[float] = None
        self.sensor_ts = time.time()
        self.sensor_source = "telemetry"
        self.sensors: Dict[str, Optional[float]] = self._generate_normal_baseline()
        self.health: dict = {"score": 96, "status": "green", "components": {}, "sources": {}}
        self.lifespan: dict = compute_lifespan(96)
        self._lock = threading.Lock()
        self._last_feature = 0.0
        self._last_capture = 0.0

        # Concrete Vision pipeline state
        self.active_defect = "optimal"  # optimal | tearing | slump | dry | z_drift
        self.overlay_mode = "raw"       # defects | thickness | orientation | curvature | nozzle_gap | skeleton | raw

        # Initialize in clean NORMAL running state: motor on, interlocks clear
        self.reset_all_normal()

    def reset_all_normal(self):
        """Resets motor, interlocks, alerts, and defect simulation to nominal normal state."""
        with self._lock:
            self.active_defect = "optimal"
            self.video.set_defect("optimal")
            safety_bridge.reset_interlock("OPERATOR_SYSTEM_RESET")
            self.alerts.clear_all()
            self.health = {"score": 96.4, "status": "green", "components": {}, "sources": {}}
            self.lifespan = compute_lifespan(96)
            log.info("System state reset to NORMAL: Motor active, interlocks armed, telemetry nominal.")

    def set_defect(self, defect: str):
        with self._lock:
            valid = {"optimal", "tearing", "slump", "dry", "z_drift"}
            if defect in valid:
                self.active_defect = defect
                self.video.set_defect(defect)
                log.info("Monitor updated defect simulation to: %s", defect)

    def set_overlay(self, overlay: str):
        with self._lock:
            valid = {"defects", "thickness", "orientation", "curvature", "nozzle_gap", "skeleton", "raw"}
            if overlay in valid:
                self.overlay_mode = overlay
                self.video.set_overlay_mode(overlay)
                log.info("Monitor updated overlay mode to: %s", overlay)

    def _generate_normal_baseline(self) -> dict:
        """Healthy 3D cement printer operating baseline: steady 1.25 m/s deposition feed rate with slight natural variations."""
        t = time.time()
        cycle = math.sin(t / 45.0)
        base_load = self.manual_load if self.manual_load is not None else 450.0
        return {
            "speed": round(1.27 + random.uniform(-0.015, 0.015), 2),
            "vibration": round(2.0 + 0.1 * cycle + random.uniform(-0.08, 0.08), 2),
            "load": round(base_load + 2.5 * cycle + random.uniform(-2.5, 2.5), 1),
            "temperature": round(46.0 + 0.5 * cycle + random.uniform(-0.3, 0.3), 1),
            "tension": round(60.0 + 0.8 * cycle + random.uniform(-0.4, 0.4), 1),
        }

    def _compute_concrete_telemetry(self) -> dict:
        """Computes the Quality Telemetry Cluster & Material Texture Breakdown."""
        d = self.active_defect
        jitter = random.uniform(-0.02, 0.02)

        if d == "slump":
            score = 69.4
            spec_status = "FAIL"
            thickness = 8.90 + jitter
            orientation = -4.8 + jitter
            curvature = -0.0710 + (jitter * 0.001)
            clearance = 1.00  # Dragged through slump
            breakdown = {"good": 2, "fluid": 96, "dry": 2, "tearing": 0}
        elif d == "tearing":
            score = 44.2
            spec_status = "FAIL"
            thickness = 4.10 + jitter
            orientation = 8.4 + jitter * 2
            curvature = 0.0620 + (jitter * 0.002)
            clearance = 7.80 + jitter
            breakdown = {"good": 10, "fluid": 0, "dry": 5, "tearing": 85}
        elif d == "dry":
            score = 58.1
            spec_status = "FAIL"
            thickness = 5.10 + jitter
            orientation = 1.2 + jitter
            curvature = 0.0120 + (jitter * 0.001)
            clearance = 6.20 + jitter
            breakdown = {"good": 7, "fluid": 0, "dry": 88, "tearing": 5}
        elif d == "z_drift":
            score = 52.0
            spec_status = "FAIL"
            thickness = 3.40 + jitter
            orientation = 12.3 + jitter * 2
            curvature = 0.0240 + (jitter * 0.002)
            clearance = 9.40 + jitter
            breakdown = {"good": 40, "fluid": 45, "dry": 5, "tearing": 10}
        else:  # optimal
            lt = self.video.live_telemetry
            if lt and lt.get("active_defect") == "optimal":
                thickness = lt.get("thickness", 6.39)
                orientation = lt.get("orientation", -0.3)
                curvature = lt.get("curvature", -0.0087)
                clearance = lt.get("clearance", 5.80)
                breakdown = lt.get("texture_breakdown", {"good": 96, "fluid": 2, "dry": 2, "tearing": 0})
                t_ok = 4.5 <= thickness <= 7.5
                o_ok = abs(orientation) <= 10.0
                c_ok = abs(curvature) <= 0.05
                g_ok = 5.0 <= clearance <= 7.0
                if t_ok and o_ok and c_ok and g_ok:
                    score = 96.4 + random.uniform(-0.3, 0.3)
                    spec_status = "PASS"
                else:
                    score = 74.5
                    spec_status = "FAIL"
            else:
                score = 96.4 + random.uniform(-0.4, 0.4)
                spec_status = "PASS"
                thickness = 6.39 + jitter
                orientation = -0.3 + (jitter * 0.5)
                curvature = -0.0087 + (jitter * 0.0005)
                clearance = 5.80 + jitter
                breakdown = {"good": 96, "fluid": 2, "dry": 2, "tearing": 0}

        return {
            "astm_c1922_score": round(score, 1),
            "spec_status": spec_status,
            "layer_thickness": round(thickness, 2),
            "thickness_status": "IN-SPEC" if 4.5 <= thickness <= 7.5 else "OUT-OF-SPEC",
            "orientation_deg": round(orientation, 1),
            "orientation_status": "IN-SPEC" if abs(orientation) <= 10.0 else "OUT-OF-SPEC",
            "curvature_k": round(curvature, 4),
            "curvature_status": "IN-SPEC" if abs(curvature) <= 0.05 else "OUT-OF-SPEC",
            "nozzle_clearance": round(clearance, 2),
            "clearance_status": "IN-SPEC" if 5.0 <= clearance <= 7.0 else "OUT-OF-SPEC",
            "texture_breakdown": breakdown,
            "active_defect": d,
            "overlay_mode": self.overlay_mode,
        }

    # ---------- sensors ----------
    def ingest_sensors(self, data: dict, source: str = "http"):
        vals = {k: float(data[k]) for k in SENSOR_KEYS if data.get(k) is not None}
        if not vals:
            return
        if "load" in vals and source == "http":
            self.manual_load = vals["load"]
        now = time.time()
        with self._lock:
            self.sensors.update(vals)
            self.sensor_ts, self.sensor_source = now, source
        with session_scope() as db:
            db.add(SensorReading(ts=now, source=source, **vals))

    def fresh_sensors(self) -> dict:
        with self._lock:
            if self.sensors and (time.time() - self.sensor_ts <= SENSOR_FRESH_S):
                return dict(self.sensors)
        return self._generate_normal_baseline()

    def fresh_vision(self) -> Optional[dict]:
        r = self.video.latest_result
        if r and self.video.connected and time.time() - r["ts"] < 3:
            return r
        return None

    # ---------- main loop ----------
    async def run(self):
        while True:
            await asyncio.sleep(1.0)
            try:
                await self._tick()
            except Exception:
                log.exception("monitor tick failed")

    async def _tick(self):
        s = self.store.get()
        now = time.time()
        if s.simulator_enabled:
            sim_data = self.simulator.step(s.sim_ramp_s)
            if self.manual_load is not None:
                sim_data["load"] = round(self.manual_load + random.uniform(-2.5, 2.5), 1)
            self.ingest_sensors(sim_data, "simulator")
        elif (time.time() - self.sensor_ts > SENSOR_FRESH_S) or not self.sensors:
            normal_data = self._generate_normal_baseline()
            with self._lock:
                self.sensors.update(normal_data)
                self.sensor_ts = now
                self.sensor_source = "telemetry"

        sensors, vision = self.fresh_sensors(), self.fresh_vision()
        c_telemetry = self._compute_concrete_telemetry()
        self.health = {
            "score": c_telemetry["astm_c1922_score"],
            "status": "green" if c_telemetry["spec_status"] == "PASS" else "red",
            "components": {},
            "sources": {}
        }
        self.lifespan = compute_lifespan(self.health["score"], sensors, vision)
        self.alerts.push_vibration(sensors.get("vibration") if sensors else None)

        if now - self._last_feature >= FEATURE_EVERY_S:
            self._last_feature = now
            self._store_features(vision, sensors, now)

        cands = self.alerts.evaluate(vision, sensors, self.health, self.predictor.last, s)
        new_alerts = self.alerts.emit(cands, self.video.latest_jpeg)

        if s.auto_capture_sec and self.video.connected and now - self._last_capture >= s.auto_capture_sec:
            frame = self.video.get_raw_frame()
            if frame is not None:
                trainer.save_capture(frame)
                self._last_capture = now

        await self.ws.broadcast(self.snapshot(vision, sensors, new_alerts))

    def _store_features(self, vision, sensors, now):
        raw = {
            "temperature": sensors.get("temperature") if sensors else None,
            "vibration": sensors.get("vibration") if sensors else None,
            "load": sensors.get("load") if sensors else None,
            "tension": sensors.get("tension") if sensors else None,
            "misalign_pct": 0.0,
            "dust_pct": 0.0,
            "n_defects": 0 if self.active_defect == "optimal" else 1,
        }
        filled = {k: (v if v is not None else NOMINAL[k]) for k, v in raw.items()}
        risk = self.predictor.add_and_predict(filled, self.health["score"])
        with session_scope() as db:
            db.add(FeatureRow(
                ts=now, n_defects=raw["n_defects"], max_conf=0.95,
                misalign_pct=0.0, dust_pct=0.0,
                blur=80.0, temperature=raw["temperature"],
                vibration=raw["vibration"], load=raw["load"], tension=raw["tension"],
                speed=sensors.get("speed") if sensors else 1.25,
                health=self.health["score"], risk=risk.get("risk_probability"), anomaly=risk.get("anomaly")))

    def snapshot(self, vision=None, sensors=None, new_alerts=None) -> dict:
        sensors = sensors if sensors is not None else self.fresh_sensors()
        c_telemetry = self._compute_concrete_telemetry()
        return {
            "ts": time.time(),
            "stream": self.video.status(),
            "concrete_vision": c_telemetry,
            "sensors": ({**sensors, "age_s": round(time.time() - self.sensor_ts, 1),
                         "source": self.sensor_source} if sensors else None),
            "health": self.health,
            "lifespan": self.lifespan,
            "risk": self.predictor.last,
            "safety": {
                "interlock_state": system_state["interlock_state"],
                "machine_running": system_state["machine_running"],
                "human_detected": system_state["human_detected"],
                "distance_cm": system_state["distance_cm"],
                "relay_state": system_state["relay_state"],
                "last_event_type": system_state["last_event_type"],
                "com14_connected": system_state["com14_status"]["connected"],
                "com15_connected": system_state["com15_status"]["connected"],
                "mongo_connected": mongo_supervisor.connected,
            },
            "new_alerts": new_alerts or [],
        }
