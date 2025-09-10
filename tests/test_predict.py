# cloudbees-mlops/tests/test_predict.py
import json, subprocess, time, requests
from pathlib import Path

# lightweight sanity test assuming server is up on :8000
def test_health_and_predict():
    health = requests.get("http://localhost:8000/healthz").json()
    assert health["ok"] is True
    body = {"rows": [[5.1, 3.5, 1.4, 0.2], [6.1, 2.8, 4.7, 1.2]]}
    r = requests.post("http://localhost:8000/predict", json=body)
    assert r.status_code == 200
    data = r.json()
    assert "version" in data and "predictions" in data
    assert len(data["predictions"]) == 2
