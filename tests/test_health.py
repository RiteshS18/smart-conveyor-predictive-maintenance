"""Unit tests for health score and nozzle lifespan calculations."""
from backend.config import Settings
from backend.health import compute_health, compute_lifespan, ramp


def test_ramp_boundaries():
    assert ramp(None, 5.0, 8.0) == 0.0
    assert ramp(3.0, 5.0, 8.0) == 0.0
    assert ramp(5.0, 5.0, 8.0) == 0.5
    assert ramp(8.0, 5.0, 8.0) == 1.0
    assert ramp(10.0, 5.0, 8.0) == 1.0


def test_compute_health_nominal():
    s = Settings()
    sensors = {"vibration": 2.0, "load": 450.0}
    vision = {
        "detections": [],
        "belt": {"belt_found": True, "offset_pct": 1.0, "dust_pct": 2.0},
    }
    res = compute_health(vision, sensors, s)
    assert res["status"] == "green"
    assert res["score"] >= 90.0
    assert res["sources"] == {"vision": True, "sensors": True}


def test_compute_health_critical_sensor_caps_score():
    s = Settings()
    sensors = {"vibration": s.vib_crit + 2.0, "load": 450.0}
    res = compute_health(None, sensors, s)
    assert res["status"] == "red"
    assert res["score"] <= 45.0


def test_compute_lifespan_degrades_with_low_health():
    nominal = compute_lifespan(96.0, {"load": 450.0, "vibration": 2.0})
    degraded = compute_lifespan(30.0, {"load": 850.0, "vibration": 7.5})
    assert nominal["days"] > degraded["days"]
    assert nominal["condition"] == "Optimal Extrusion"
    assert degraded["condition"] in ("High Degradation", "Critical Tool Replacement")
