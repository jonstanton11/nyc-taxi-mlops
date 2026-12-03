"""Deploy: si la ultima version registrada mejora a @best, le pasa el alias y recarga la API."""
import mlflow
import requests
from mlflow.exceptions import MlflowException

from pipeline.config import ALIAS, API_URL, MLFLOW_TRACKING_URI, MODEL_NAME


def latest_version(client) -> str:
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise SystemExit(f"No hay versiones registradas de {MODEL_NAME}")
    return str(max(int(v.version) for v in versions))


def deploy() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.MlflowClient()

    version = latest_version(client)
    new_rmse = float(client.get_model_version(MODEL_NAME, version).tags.get("rmse", "inf"))

    try:
        current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        cur_version, cur_rmse = current.version, float(current.tags.get("rmse", "inf"))
    except MlflowException:
        cur_version, cur_rmse = None, float("inf")

    if new_rmse < cur_rmse:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
        print(f"Nueva @{ALIAS}: version {version} (rmse {new_rmse:.4f} < {cur_rmse:.4f})")
    else:
        print(f"Se mantiene @{ALIAS} en la version {cur_version} (rmse {cur_rmse:.4f} <= {new_rmse:.4f})")
        return

    try:
        r = requests.post(f"{API_URL}/reload", timeout=120)
        r.raise_for_status()
        print(f"API recargada: {r.json()}")
    except Exception as e:
        print(f"AVISO: no se pudo recargar la API ({e}). Llama a POST /reload a mano.")


if __name__ == "__main__":
    deploy()
