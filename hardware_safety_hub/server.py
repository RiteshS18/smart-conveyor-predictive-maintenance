"""
Hardware Safety Hub & Radar Interlock Command Server
----------------------------------------------------
- Connects directly to ESP32s on COM14 (Remote Radar) and COM15 (Printer Receiver).
- Real-time bidirectional serial communication & emergency stop relay control.
- Persists all telemetry ticks and safety breach events into MongoDB (hardware_safety_db).
- Real-time WebSocket streaming at low latency (<20ms).
"""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional, List

# Ensure parent directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.safety_hub import (
    mongo_supervisor,
    safety_bridge,
    system_state,
    connected_safety_clients,
    safety_ws_broadcast_loop,
)

STATIC_DIR = os.path.join(BASE_DIR, "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    safety_bridge.start()
    task = asyncio.create_task(safety_ws_broadcast_loop())
    yield
    task.cancel()
    safety_bridge.stop()
    mongo_supervisor.close()


app = FastAPI(
    title="Hardware Safety & Radar Interlock Hub",
    version="2.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def get_dashboard():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/status")
@app.get("/api/safety/status")
def get_status():
    return {
        "state": system_state,
        "mongo": {
            "connected": mongo_supervisor.connected,
            "uri": mongo_supervisor.uri,
            "total_events": system_state["total_events"]
        }
    }


class StopRequest(BaseModel):
    trigger: Optional[str] = "DASHBOARD_E_STOP_BUTTON"


@app.post("/api/emergency-stop")
@app.post("/api/safety/emergency-stop")
def api_emergency_stop(req: Optional[StopRequest] = None):
    trigger = req.trigger if req and req.trigger else "DASHBOARD_E_STOP_BUTTON"
    safety_bridge.trigger_emergency_stop(trigger)
    return {
        "status": "success",
        "interlock_state": system_state["interlock_state"],
        "relay_state": system_state["relay_state"]
    }


@app.post("/api/resume")
@app.post("/api/safety/resume")
def api_resume():
    safety_bridge.reset_interlock("DASHBOARD_OPERATOR_RESUME")
    return {
        "status": "success",
        "interlock_state": system_state["interlock_state"],
        "relay_state": system_state["relay_state"]
    }


class SimulateRequest(BaseModel):
    mode: Optional[str] = None
    distance: Optional[float] = None


@app.post("/api/simulate")
@app.post("/api/safety/simulate")
def api_simulate(req: Optional[SimulateRequest] = None):
    mode = req.mode if req else None
    distance = req.distance if req else None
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


class MongoConfigRequest(BaseModel):
    uri: str


@app.post("/api/config/mongo")
@app.post("/api/safety/config/mongo")
def api_config_mongo(req: MongoConfigRequest):
    success = mongo_supervisor.connect(req.uri)
    return {"status": "connected" if success else "failed", "uri": mongo_supervisor.uri, "connected": success}


@app.get("/api/events")
@app.get("/api/safety/events")
def api_get_events(limit: int = 50):
    events = mongo_supervisor.get_recent_events(limit=min(limit, 200))
    return {"events": events, "count": len(events), "mongo_connected": mongo_supervisor.connected}


@app.websocket("/ws/telemetry")
@app.websocket("/ws/safety")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    connected_safety_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        connected_safety_clients.discard(websocket)
    except Exception:
        connected_safety_clients.discard(websocket)


if __name__ == "__main__":
    print("\n=======================================================")
    print("  HARDWARE SAFETY & RADAR INTERLOCK COMMAND CENTER")
    print("  URL: http://localhost:8088")
    print("=======================================================\n")
    uvicorn.run(app, host="0.0.0.0", port=8088, log_level="info")
