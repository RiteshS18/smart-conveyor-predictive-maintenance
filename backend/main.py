"""FastAPI entrypoint.   Run:  uvicorn backend.main:app --reload   then open http://localhost:8000"""
from __future__ import annotations

import asyncio
import csv
import io
import logging
import threading
import time
from contextlib import asynccontextmanager

from datetime import datetime
from typing import Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from .alerts import AlertEngine
from .config import CLASSES, FRONTEND_DIR, IMAGES_DIR, MODELS_DIR, SNAP_DIR, settings_store
from .db import Alert, FeatureRow, SensorReading, session_scope
from .ml.predictor import Predictor
from .monitor import Monitor, WSManager
from .schemas import DeployIn, LabelsIn, SensorIn, StreamConnect, ToggleIn, TrainParams
from .sensors.mqtt_client import MqttBridge
from .sensors.simulator import Simulator
from .training import trainer
from .video import VideoService, make_placeholder
from .vision.detector import Detector
from .safety_hub import (
    mongo_supervisor,
    safety_bridge,
    system_state,
    connected_safety_clients,
    safety_ws_broadcast_loop,
)
from sqlalchemy import select

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

store = settings_store
detector = Detector()
video = VideoService(store, detector)
predictor = Predictor()
alert_engine = AlertEngine()
simulator = Simulator()
ws_manager = WSManager()
monitor = Monitor(store, video, predictor, alert_engine, simulator, ws_manager)
mqtt = MqttBridge(monitor.ingest_sensors)
training = trainer.TrainingManager()


def _activate_model(version: str) -> bool:
    path = MODELS_DIR / version / "best.pt"
    if path.exists() and detector.load(path):
        store.update({"active_model": version})
        return True
    return False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    s = store.get()
    if s.active_model:
        _activate_model(s.active_model)
    threading.Thread(target=predictor.load_or_bootstrap, daemon=True).start()
    if s.mqtt_enabled:
        mqtt.start(s.mqtt_host, s.mqtt_port, s.mqtt_topic)
    safety_bridge.start()
    safety_task = asyncio.create_task(safety_ws_broadcast_loop())
    task = asyncio.create_task(monitor.run())
    yield
    task.cancel()
    safety_task.cancel()
    safety_bridge.stop()
    video.stop()
    mqtt.stop()
    mongo_supervisor.close()


app = FastAPI(title="3DCP Guard - 3D Cement Printing & Extrusion SCADA", lifespan=lifespan)


# ------------------------------------------------------------------ stream / video
@app.post("/api/stream/connect")
def stream_connect(body: StreamConnect):
    clean = body.url.strip()
    store.update({"stream_url": clean})
    video.start(clean)
    time.sleep(0.35)
    return video.status()


@app.post("/api/stream/disconnect")
def stream_disconnect():
    video.stop()
    return video.status()


@app.get("/api/stream/status")
def stream_status():
    return video.status()


_cached_devices = None
_cached_devices_ts = 0.0


@app.get("/api/stream/devices")
def stream_devices():
    global _cached_devices, _cached_devices_ts
    now = time.time()
    if _cached_devices is not None and (now - _cached_devices_ts < 15.0):
        return {"devices": _cached_devices}
    devs = [
        {"id": "sim", "name": "🏗️ 3DCP Extrusion Feed (Live Demo)"},
        {"id": "sample_good", "name": "✅ 3DCP Nominal Print (Sample TIFF)"},
        {"id": "sample_bad", "name": "⚠️ 3DCP Defective Print (Sample TIFF)"},
    ]
    import cv2
    import os
    for idx in range(2):
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    devs.append({"id": str(idx), "name": f"📷 Physical Webcam #{idx}"})
                cap.release()
        except Exception:
            pass
    _cached_devices = devs
    _cached_devices_ts = now
    return {"devices": devs}


@app.get("/video_feed")
async def video_feed():
    async def gen():
        while True:
            st = video
            jpg = st.latest_jpeg if st.latest_jpeg else make_placeholder("Initializing Gantry Cam...")
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(0.033)  # ~30 fps
    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/frame.jpg")
@app.get("/api/stream/frame")
def single_frame():
    st = video
    jpg = st.latest_jpeg if st.latest_jpeg else make_placeholder("Initializing Gantry Cam...")
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json(monitor.snapshot())
        while True:
            await ws.receive_text()      # keep-alive; client sends nothing important
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:  # noqa: BLE001
        ws_manager.disconnect(ws)


# ------------------------------------------------------------------ sensors / simulator
@app.post("/api/sensors")
def post_sensors(body: SensorIn):
    data = body.model_dump(exclude_none=True)
    if not data:
        raise HTTPException(400, "No sensor values supplied")
    monitor.ingest_sensors(data, "http")
    return {"ok": True}


@app.get("/api/sensors/history")
def sensors_history(minutes: int = 30):
    cutoff = time.time() - max(1, min(minutes, 1440)) * 60
    with session_scope() as db:
        rows = db.execute(select(SensorReading).where(SensorReading.ts >= cutoff)
                          .order_by(SensorReading.ts)).scalars().all()
    stride = max(1, len(rows) // 600)
    rows = rows[::stride]
    return {k: [getattr(r, k) for r in rows] for k in ("ts", "temperature", "vibration", "load", "speed", "tension")}


@app.post("/api/simulator/toggle")
def simulator_toggle(body: ToggleIn):
    new = (not store.get().simulator_enabled) if body.enabled is None else body.enabled
    store.update({"simulator_enabled": new})
    if not new:
        simulator.inject = False
    return {"enabled": new}


@app.post("/api/simulator/fault")
def simulator_fault(body: ToggleIn):
    simulator.inject = (not simulator.inject) if body.enabled is None else body.enabled
    return {"inject": simulator.inject}


# ------------------------------------------------------------------ settings
@app.get("/api/settings")
def get_settings():
    return {**store.get().model_dump(), "classes": CLASSES}


@app.post("/api/settings")
def post_settings(patch: dict):
    before = store.get()
    try:
        new = store.update(patch)
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False))
    if (before.mqtt_enabled, before.mqtt_host, before.mqtt_port, before.mqtt_topic) != \
            (new.mqtt_enabled, new.mqtt_host, new.mqtt_port, new.mqtt_topic):
        mqtt.start(new.mqtt_host, new.mqtt_port, new.mqtt_topic) if new.mqtt_enabled else mqtt.stop()
    return new


# ------------------------------------------------------------------ alerts
def _alert_dict(a: Alert) -> dict:
    return {"id": a.id, "ts": a.ts, "severity": a.severity, "kind": a.kind, "message": a.message,
            "snapshot": f"/snapshots/{a.snapshot}" if a.snapshot else None, "acknowledged": a.acknowledged}


@app.get("/api/alerts")
def get_alerts(limit: int = 100, severity: str = "", acknowledged: str = ""):
    q = select(Alert).order_by(Alert.ts.desc()).limit(min(limit, 1000))
    if severity:
        q = q.where(Alert.severity == severity)
    if acknowledged in ("true", "false"):
        q = q.where(Alert.acknowledged == (acknowledged == "true"))
    with session_scope() as db:
        return [_alert_dict(a) for a in db.execute(q).scalars().all()]


@app.post("/api/alerts/{alert_id}/ack")
def ack_alert(alert_id: int):
    with session_scope() as db:
        a = db.get(Alert, alert_id)
        if not a:
            raise HTTPException(404, "Alert not found")
        a.acknowledged = True
    return {"ok": True}


@app.get("/api/alerts/export.csv")
def export_alerts():
    with session_scope() as db:
        rows = db.execute(select(Alert).order_by(Alert.ts.desc())).scalars().all()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "time", "severity", "kind", "message", "acknowledged", "snapshot"])
    for a in rows:
        w.writerow([a.id, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(a.ts)), a.severity,
                    a.kind, a.message, a.acknowledged, a.snapshot or ""])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=alerts.csv"})


# ------------------------------------------------------------------ prediction
@app.get("/api/predict/risk")
def predict_risk():
    return predictor.last


@app.post("/api/predict/retrain")
def predict_retrain():
    if predictor.training:
        raise HTTPException(409, "Already training")
    threading.Thread(target=predictor.retrain, daemon=True).start()
    return {"ok": True}


@app.get("/api/predict/history")
def predict_history(minutes: int = 60):
    cutoff = time.time() - max(1, min(minutes, 1440)) * 60
    with session_scope() as db:
        rows = db.execute(select(FeatureRow).where(FeatureRow.ts >= cutoff)
                          .order_by(FeatureRow.ts)).scalars().all()
    stride = max(1, len(rows) // 500)
    rows = rows[::stride]
    return {k: [getattr(r, k) for r in rows] for k in ("ts", "health", "risk", "anomaly")}


# ------------------------------------------------------------------ dataset / labels
@app.post("/api/dataset/capture")
def dataset_capture():
    frame = video.get_raw_frame()
    if frame is None:
        raise HTTPException(409, "No live frame - connect a stream first")
    return {"name": trainer.save_capture(frame)}


@app.get("/api/dataset/images")
def dataset_images():
    return {"images": trainer.list_images(), "uploads": trainer.list_uploads(),
            "labeled": sum(1 for i in trainer.list_images() if i["labeled"])}


@app.delete("/api/dataset/images/{name}")
def dataset_delete(name: str):
    try:
        trainer.delete_image(name)
    except FileNotFoundError:
        raise HTTPException(404, "Image not found")
    return {"ok": True}


@app.post("/api/dataset/upload")
async def dataset_upload(file: UploadFile = File(...)):
    try:
        return trainer.import_zip(await file.read(), file.filename or "upload.zip")
    except (ValueError, Exception) as e:  # noqa: BLE001
        raise HTTPException(400, str(e))


@app.get("/api/labels/{image}")
def get_labels(image: str):
    try:
        trainer.safe_image_path(image)
    except FileNotFoundError:
        raise HTTPException(404, "Image not found")
    return {"boxes": trainer.load_labels(image), "classes": CLASSES}


@app.post("/api/labels/{image}")
def post_labels(image: str, body: LabelsIn):
    try:
        trainer.save_labels(image, [b.model_dump() for b in body.boxes])
    except FileNotFoundError:
        raise HTTPException(404, "Image not found")
    return {"ok": True}


@app.post("/api/autolabel/{image}")
def auto_label(image: str):
    """Run the current detector on a dataset image and return boxes in normalised YOLO format."""
    import cv2 as _cv2
    try:
        img_path = trainer.safe_image_path(image)
    except FileNotFoundError:
        raise HTTPException(404, "Image not found")
    frame = _cv2.imread(str(img_path))
    if frame is None:
        raise HTTPException(400, "Cannot decode image")
    s = store.get()
    dets = detector.detect(frame, s.conf_threshold)
    h, w = frame.shape[:2]
    boxes = []
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        cls_name = d["cls"]
        cls_idx = CLASSES.index(cls_name) if cls_name in CLASSES else 0
        boxes.append({"cls": cls_idx, "cx": round(cx, 6), "cy": round(cy, 6),
                      "w": round(bw, 6), "h": round(bh, 6),
                      "conf": d["conf"], "cls_name": cls_name})
    return {"boxes": boxes, "classes": CLASSES, "frame_size": [w, h]}


# ------------------------------------------------------------------ training / models
@app.post("/api/train/start")
def train_start(p: TrainParams):
    try:
        return training.start(p.model_dump())
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/train/status")
def train_status():
    return training.status


@app.get("/api/models")
def models():
    return {"models": trainer.list_models(store.get().active_model),
            "demo_mode": detector.demo_mode, "error": detector.error}


@app.post("/api/model/deploy")
def model_deploy(body: DeployIn):
    if not _activate_model(body.version):
        raise HTTPException(400, detector.error or f"Model {body.version} not found")
    return {"active": body.version}


@app.post("/api/model/unload")
def model_unload():
    detector.unload()
    store.update({"active_model": ""})
    return {"ok": True}


@app.get("/api/state")
def state():
    return monitor.snapshot()


# ------------------------------------------------------------------ hardware safety & e-stop
class SafetyStopIn(BaseModel):
    trigger: Optional[str] = "DASHBOARD_E_STOP_BUTTON"


class SafetyMongoConfigIn(BaseModel):
    uri: str


@app.get("/labeller")
@app.get("/labeller.html")
def get_labeller_page():
    page_path = FRONTEND_DIR / "labeller.html"
    if page_path.exists():
        return FileResponse(page_path)
    raise HTTPException(404, "Labeller page not found")


@app.get("/safety")
@app.get("/safety.html")
def get_safety_page():
    page_path = FRONTEND_DIR / "safety.html"
    if page_path.exists():
        return FileResponse(page_path)
    raise HTTPException(404, "Safety page not found")


@app.get("/api/safety/status")
@app.get("/api/status")
def safety_status():
    return {
        "state": system_state,
        "mongo": {
            "connected": mongo_supervisor.connected,
            "uri": mongo_supervisor.uri,
            "total_events": system_state["total_events"],
        },
    }


@app.post("/api/safety/emergency-stop")
@app.post("/api/emergency-stop")
def safety_emergency_stop(body: Optional[SafetyStopIn] = None):
    trigger = body.trigger if body and body.trigger else "DASHBOARD_E_STOP_BUTTON"
    safety_bridge.trigger_emergency_stop(trigger)
    return {
        "status": "success",
        "interlock_state": system_state["interlock_state"],
        "relay_state": system_state["relay_state"],
    }


@app.post("/api/safety/resume")
@app.post("/api/resume")
def safety_resume():
    safety_bridge.reset_interlock("DASHBOARD_OPERATOR_RESUME")
    return {
        "status": "success",
        "interlock_state": system_state["interlock_state"],
        "relay_state": system_state["relay_state"],
    }


class SafetySimulateIn(BaseModel):
    mode: Optional[str] = None
    distance: Optional[float] = None


@app.post("/api/safety/simulate")
def safety_simulate(body: Optional[SafetySimulateIn] = None):
    mode = body.mode if body else None
    distance = body.distance if body else None
    if mode == "intruder":
        safety_bridge.start_intruder_sim()
    elif mode == "trip":
        safety_bridge.set_manual_distance(32.5, duration=15.0)
    elif mode == "safe":
        safety_bridge.intruder_sim_active = False
        safety_bridge.manual_override_dist = None
        safety_bridge.reset_interlock("SIMULATED_MANUAL_RESET")
    elif distance is not None:
        safety_bridge.set_manual_distance(distance, duration=15.0)
    return {
        "status": "ok",
        "distance": system_state["distance_cm"],
        "interlock_state": system_state["interlock_state"],
        "relay_state": system_state["relay_state"]
    }


@app.get("/api/safety/events")
@app.get("/api/events")
def safety_events(limit: int = 50):
    events = mongo_supervisor.get_recent_events(limit=min(limit, 200))
    return {"events": events, "count": len(events), "mongo_connected": mongo_supervisor.connected}


@app.post("/api/safety/config/mongo")
@app.post("/api/config/mongo")
def safety_config_mongo(body: SafetyMongoConfigIn):
    connected = mongo_supervisor.connect(body.uri)
    return {"status": "connected" if connected else "failed", "uri": mongo_supervisor.uri, "connected": connected}


@app.websocket("/ws/safety")
@app.websocket("/ws/telemetry")
async def ws_safety(ws: WebSocket):
    await ws.accept()
    connected_safety_clients.add(ws)
    try:
        await ws.send_json({
            "timestamp": datetime.now().isoformat(),
            "interlock_state": system_state["interlock_state"],
            "machine_running": system_state["machine_running"],
            "human_detected": system_state["human_detected"],
            "distance_cm": system_state["distance_cm"],
            "threshold_cm": system_state["threshold_cm"],
            "relay_state": system_state["relay_state"],
            "com14": system_state["com14_status"],
            "com15": system_state["com15_status"],
            "mongo_connected": mongo_supervisor.connected,
            "raw_logs": system_state["raw_logs"][-15:],
        })
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        connected_safety_clients.discard(ws)
    except Exception:
        connected_safety_clients.discard(ws)


class DefectSimIn(BaseModel):
    defect: str  # optimal | tearing | slump | dry | z_drift


class OverlaySetIn(BaseModel):
    overlay: str  # defects | thickness | orientation | curvature | nozzle_gap | skeleton | raw


@app.post("/api/defect/simulate")
@app.post("/api/simulate_defect")
def simulate_defect(body: DefectSimIn):
    monitor.set_defect(body.defect)
    return {"ok": True, "defect": monitor.active_defect, "telemetry": monitor._compute_concrete_telemetry()}


@app.post("/api/overlay/set")
@app.post("/api/set_overlay")
def set_overlay(body: OverlaySetIn):
    monitor.set_overlay(body.overlay)
    return {"ok": True, "overlay": monitor.overlay_mode}


class SafetyThresholdIn(BaseModel):
    threshold_cm: float


@app.post("/api/safety/threshold")
def safety_set_threshold(body: SafetyThresholdIn):
    clamped = max(20.0, min(280.0, float(body.threshold_cm)))
    system_state["threshold_cm"] = round(clamped, 1)
    return {"ok": True, "threshold_cm": system_state["threshold_cm"]}


@app.post("/api/safety/reset")
def safety_reset_all():
    monitor.reset_all_normal()
    return {
        "ok": True,
        "interlock_state": system_state["interlock_state"],
        "machine_running": system_state["machine_running"],
        "relay_state": system_state["relay_state"],
        "defect": monitor.active_defect
    }


@app.get("/api/concrete_telemetry")
def get_concrete_telemetry():
    return monitor._compute_concrete_telemetry()


# ------------------------------------------------------------------ static
app.mount("/snapshots", StaticFiles(directory=SNAP_DIR), name="snapshots")
app.mount("/dataset-images", StaticFiles(directory=IMAGES_DIR), name="dataset-images")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
