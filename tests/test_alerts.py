"""Unit tests for AlertEngine evaluation, deduplication, and cooldowns."""
from backend.alerts import AlertEngine
from backend.config import Settings


def test_evaluate_nominal_produces_no_alerts():
    eng = AlertEngine()
    s = Settings()
    health = {"score": 96.0, "status": "green"}
    sensors = {"vibration": 2.0, "load": 450.0}
    cands = eng.evaluate(None, sensors, health, None, s)
    assert cands == []


def test_evaluate_critical_vibration_and_defect():
    eng = AlertEngine()
    s = Settings()
    health = {"score": 40.0, "status": "red"}
    sensors = {"vibration": s.vib_crit + 1.0, "load": 450.0}
    vision = {"detections": [{"cls": "layer_tear", "conf": 0.91}], "blur_ok": True}
    cands = eng.evaluate(vision, sensors, health, None, s)
    keys = {c["key"]: c["severity"] for c in cands}
    assert keys["sensor:vibration"] == "critical"
    assert keys["defect:layer_tear"] == "critical"
    assert keys["health_red"] == "critical"


def test_emit_deduplicates_within_cooldown(monkeypatch, tmp_path):
    from backend import alerts as alerts_mod
    monkeypatch.setattr(alerts_mod, "SNAP_DIR", tmp_path)

    eng = AlertEngine()
    cands = [{"key": "sensor:vibration", "severity": "critical", "kind": "vibration", "message": "Vib high"}]
    first = eng.emit(cands, None)
    second = eng.emit(cands, None)
    assert len(first) == 1
    assert len(second) == 0

    eng.clear_all()
    third = eng.emit(cands, None)
    assert len(third) == 1
