import os

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "nyc-taxi-prediction")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "best")
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

app = FastAPI(title="NYC Taxi Duration Prediction")

_model = None
_model_version = None


class Ride(BaseModel):
    PULocationID: int
    DOLocationID: int
    trip_distance: float


def load_model():
    """Carga la version que tenga el alias @best en ese momento."""
    global _model, _model_version
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    _model = mlflow.pyfunc.load_model(MODEL_URI)
    _model_version = mv.version


def get_model():
    if _model is None:
        try:
            load_model()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"No se pudo cargar {MODEL_URI}: {e}")
    return _model


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI, "model_loaded": _model is not None,
            "model_version": _model_version}


@app.post("/predict")
def predict(ride: Ride):
    model = get_model()
    df = pd.DataFrame([ride.model_dump()]).astype(
        {"PULocationID": "int64", "DOLocationID": "int64", "trip_distance": "float64"}
    )
    duration = float(model.predict(df)[0])
    return {"duration": round(duration, 2), "model_uri": MODEL_URI, "model_version": _model_version}


@app.post("/reload")
def reload_model():
    """Vuelve a leer @best (por si Airflow ha promocionado un modelo nuevo)."""
    try:
        load_model()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"reloaded": True, "model_version": _model_version}
