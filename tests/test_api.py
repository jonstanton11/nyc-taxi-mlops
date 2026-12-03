from fastapi.testclient import TestClient

import main

RIDE = {"PULocationID": 43, "DOLocationID": 151, "trip_distance": 1.01}


class FakeModel:
    def predict(self, df):
        assert list(df.columns) == ["PULocationID", "DOLocationID", "trip_distance"]
        return [7.5]


def test_predict(monkeypatch):
    monkeypatch.setattr(main, "_model", FakeModel())
    monkeypatch.setattr(main, "_model_version", "3")
    r = TestClient(main.app).post("/predict", json=RIDE)
    assert r.status_code == 200
    assert r.json()["duration"] == 7.5
    assert r.json()["model_version"] == "3"


def test_predict_rejects_bad_input(monkeypatch):
    monkeypatch.setattr(main, "_model", FakeModel())
    r = TestClient(main.app).post("/predict", json={"PULocationID": "abc"})
    assert r.status_code == 422


def test_predict_returns_503_when_model_cannot_load(monkeypatch):
    def boom():
        raise RuntimeError("MLflow caido")

    monkeypatch.setattr(main, "_model", None)
    monkeypatch.setattr(main, "load_model", boom)
    r = TestClient(main.app).post("/predict", json=RIDE)
    assert r.status_code == 503
