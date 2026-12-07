# 3DCP Guard - 3D Cement Printing & Extrusion Telemetry SCADA

Nozzle/IP camera + computer vision + sensors + ML. Connect an extrusion camera in the web dashboard to get live
annotated video, bead-misalignment and layer slump estimates, a Print Health Score, alerts and tool failure-risk
prediction. Data collection, training, and model hot-swap are built into the UI.

> **Status: working base (v0.1).** 3D Concrete & Cement Extrusion Telemetry SCADA.

## Quick start

```bash
uvicorn backend.main:app --reload --port 8000
```
Open **http://localhost:8000**.

Then **Settings -> Enable simulator** to get simulated extrusion and sensor data, and **Inject fault** to watch the
print health score drop, extrusion alerts fire and the failure risk rise.

## Connect the phone camera
1. Install **IP Webcam** (Android) -> *Start server*. Phone and PC must be on the same Wi-Fi.
2. Note the URL it shows, e.g. `http://192.168.1.10:8080`.
3. In the dashboard paste `http://192.168.1.10:8080/video` and click **Connect**.
   (Try `/videofeed` if `/video` fails. Enter `0` to use the PC webcam.)
4. For less blur: lock exposure, add steady LED light, choose 720p/60 fps in the app, keep the phone plugged in.

## Real sensors (ESP32)
Flash `firmware/ESP32_sensor_node.ino`, set Wi-Fi + your PC's IP. It POSTs JSON each second:

| Sensor | Part | ESP32 pins |
|---|---|---|
| Temperature | DS18B20 (+4.7k pull-up) | GPIO 4 |
| Vibration | MPU6050 | SDA 21, SCL 22 |
| Load | HX711 + load cell | DT 16, SCK 17 |
| Belt speed | Hall sensor + magnet | GPIO 27 |

Any device can also `POST /api/sensors` or publish to MQTT topic `conveyor/sensors` (enable in settings).
Missing sensors are fine: the dashboard only uses what it receives.

## Workflow: collect -> label -> train -> deploy
1. **Dataset & Training -> Capture** frames (or auto-capture) with healthy belt and (staged) defects.
2. Label them (Roboflow / LabelImg), then **upload the YOLO-format zip**. (In-app labelling UI is the next phase;
   the label API already exists.)
3. Pick base model, epochs -> **Start training** (needs `ultralytics`; GPU recommended, CPU works for yolov8n).
4. When it finishes, **Deploy to live feed**. The "demo mode" banner disappears and detections appear.

## How the score and prediction work
* **Health score** = 100 - weighted penalties (defects, misalignment, dust, temperature, vibration, load, tension).
  Weights are re-normalised over the sources that currently have data, and the score is capped by the worst single
  component, so one critical reading always turns it red.
* **Anomaly detector** (Isolation Forest) learns "normal" from the first ~10 min of healthy live data.
* **Failure risk / RUL** (Random Forest) is bootstrapped on **synthetic** run-to-failure data. It demonstrates the
  pipeline; train it on your own labelled history for real predictions.

## Project layout
```
backend/   main.py (API) | video.py (stream+vision threads) | monitor.py (fusion loop, WebSocket)
           safety_hub.py (ESP32 serial radar interlock + MongoDB audit)
           health.py | alerts.py | config.py | db.py | schemas.py
           vision/ (belt.py, detector.py) | sensors/ (simulator.py, mqtt_client.py)
           ml/predictor.py | training/trainer.py
frontend/  index.html, css/style.css, js/app.js   (plain JS + Chart.js, no build step)
           safety.html (Hardware Safety Hub & Radar Interlock Command Center)
           labeller.html (In-browser YOLO Defect Labeller with auto-label assist)
firmware/  ESP32_sensor_node.ino
scripts/   make_test_video.py
tests/     test_health.py | test_alerts.py | test_api.py
```

## Vision Overlays & Safety Hub
* **7 CV Overlays** (`/api/overlay/set`): `raw`, `defects`, `thickness`, `orientation`, `curvature`, `nozzle_gap`, `skeleton`.
* **5 Defect Simulation Modes** (`/api/defect/simulate`): `optimal`, `tearing`, `slump`, `dry`, `z_drift`.
* **Hardware Safety Hub** (`/safety.html`): Real-time ESP32 radar proximity interlock (`COM14`/`COM15`), manual E-STOP (`/api/safety/emergency-stop`), perimeter threshold (`/api/safety/threshold`), and MongoDB/local JSON audit log (`/api/safety/events`).
* **In-Browser Defect Labeller** (`/labeller.html`): Draw bounding boxes, run auto-label (`/api/autolabel/{image}`), and save YOLO labels (`/api/labels/{image}`).

## Running tests
```bash
pytest -v
```

## API (selected)
`POST /api/stream/connect {url}` | `GET /video_feed` | `WS /ws/live` | `POST /api/sensors` | `GET /api/sensors/history`
| `GET/POST /api/settings` | `GET /api/alerts` | `POST /api/alerts/{id}/ack` | `GET /api/predict/risk`
| `POST /api/dataset/capture` | `POST /api/dataset/upload` | `POST /api/train/start` | `GET /api/train/status`
| `POST /api/model/deploy` | `POST /api/simulator/toggle` | `POST /api/simulator/fault`.  Interactive docs: `/docs`.

## Known limits
Camera sees the surface only: internal cord damage, tension and overheating need the sensors. The belt-edge
tracker assumes two clear straight belt edges. Phones are fine for a prototype, not for a dusty mine.
