"""Integration tests for FastAPI HTTP endpoints."""
from fastapi.testclient import TestClient

from backend.main import app


def test_core_pages_and_state():
    with TestClient(app) as client:
        for path in ("/", "/labeller.html", "/safety.html", "/api/state", "/api/settings"):
            res = client.get(path)
            assert res.status_code == 200


def test_defect_simulation_transitions():
    with TestClient(app) as client:
        for defect in ("tearing", "slump", "dry", "z_drift"):
            res = client.post("/api/defect/simulate", json={"defect": defect})
            assert res.status_code == 200
            assert res.json()["telemetry"]["spec_status"] == "FAIL"

        res = client.post("/api/defect/simulate", json={"defect": "optimal"})
        assert res.status_code == 200
        tel = res.json()["telemetry"]
        assert tel["spec_status"] == "PASS"
        assert tel["astm_c1922_score"] > 90.0


def test_overlay_and_safety_interlock():
    with TestClient(app) as client:
        for ov in ("defects", "thickness", "orientation", "curvature", "nozzle_gap", "skeleton", "raw"):
            res = client.post("/api/overlay/set", json={"overlay": ov})
            assert res.status_code == 200
            assert res.json()["overlay"] == ov

        stop_res = client.post("/api/safety/emergency-stop", json={"trigger": "PYTEST_ESTOP"})
        assert stop_res.status_code == 200
        assert stop_res.json()["interlock_state"] == "EMERGENCY_STOPPED"

        reset_res = client.post("/api/safety/reset")
        assert reset_res.status_code == 200
        assert reset_res.json()["interlock_state"] == "ARMED_SAFE"
        assert reset_res.json()["machine_running"] is True

        thresh_res = client.post("/api/safety/threshold", json={"threshold_cm": 140.0})
        assert thresh_res.status_code == 200
        assert thresh_res.json()["threshold_cm"] == 140.0
        # restore default
        client.post("/api/safety/threshold", json={"threshold_cm": 150.0})
