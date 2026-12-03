"""Monitoring: calidad del dato, data drift (Evidently) y rendimiento de @best para un mes.

Compara el mes indicado con el mes con el que se entreno @best, guarda una fila en la tabla
monitoring_metrics de PostgreSQL (la que lee Grafana) y sube el informe HTML de Evidently a MLflow.
"""
import json
from datetime import date

import mlflow
import pandas as pd
import psycopg2
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from pipeline.config import (ALIAS, MLFLOW_TRACKING_URI, MODEL_NAME, MONITORING_DB_URI,
                             MONITORING_EXPERIMENT, REPORTS_DIR, clean_path, month_str, parse_args,
                             stats_path)
from pipeline.features import RAW_FEATURES, TARGET

COLUMNS = RAW_FEATURES + [TARGET, "prediction"]
DEFINITION = DataDefinition(
    numerical_columns=["trip_distance", TARGET, "prediction"],
    categorical_columns=["PULocationID", "DOLocationID"],
)

UPSERT = """
INSERT INTO monitoring_metrics (month, model_version, rows_raw, rows_clean, filtered_share,
    missing_share, drifted_columns, drifted_share, drift_trip_distance, drift_prediction, rmse, mae)
VALUES (%(month)s, %(model_version)s, %(rows_raw)s, %(rows_clean)s, %(filtered_share)s,
    %(missing_share)s, %(drifted_columns)s, %(drifted_share)s, %(drift_trip_distance)s,
    %(drift_prediction)s, %(rmse)s, %(mae)s)
ON CONFLICT (month, model_version) DO UPDATE SET
    rows_raw = EXCLUDED.rows_raw, rows_clean = EXCLUDED.rows_clean,
    filtered_share = EXCLUDED.filtered_share, missing_share = EXCLUDED.missing_share,
    drifted_columns = EXCLUDED.drifted_columns, drifted_share = EXCLUDED.drifted_share,
    drift_trip_distance = EXCLUDED.drift_trip_distance, drift_prediction = EXCLUDED.drift_prediction,
    rmse = EXCLUDED.rmse, mae = EXCLUDED.mae, created_at = now()
"""


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_drift(result: dict) -> dict:
    """Saca del resultado de Evidently el numero/proporcion de columnas con drift y dos scores."""
    out = {"drifted_columns": None, "drifted_share": None,
           "drift_trip_distance": None, "drift_prediction": None}
    for m in result.get("metrics", []):
        name = str(m.get("metric_id") or m.get("metric_name") or m.get("id") or "")
        value = m.get("value")
        if "DriftedColumnsCount" in name and isinstance(value, dict):
            count = _num(value.get("count"))
            out["drifted_columns"] = int(count) if count is not None else None
            out["drifted_share"] = _num(value.get("share"))
        elif "ValueDrift" in name and "trip_distance" in name:
            out["drift_trip_distance"] = _num(value)
        elif "ValueDrift" in name and "prediction" in name:
            out["drift_prediction"] = _num(value)
    if all(v is None for v in out.values()):
        names = [str(m.get("metric_id") or m.get("metric_name")) for m in result.get("metrics", [])][:10]
        print(f"AVISO: no se reconocieron metricas de drift. Claves: {list(result)}; metricas: {names}")
    return out


def monitor(year: int, month: int) -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.MlflowClient()

    mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    ref_y, ref_m = (int(x) for x in mv.tags["train_month"].split("-"))
    print(f"@{ALIAS} = version {mv.version}, entrenada con {mv.tags['train_month']}")

    reference = pd.read_parquet(clean_path(ref_y, ref_m))
    current = pd.read_parquet(clean_path(year, month))
    reference["prediction"] = model.predict(reference[RAW_FEATURES])
    current["prediction"] = model.predict(current[RAW_FEATURES])

    # Rendimiento del modelo sobre los viajes reales del mes
    rmse = root_mean_squared_error(current[TARGET], current["prediction"])
    mae = mean_absolute_error(current[TARGET], current["prediction"])

    # Calidad del dato (calculada en la limpieza)
    stats = json.loads(stats_path(year, month).read_text())

    # Data drift con Evidently: mes actual frente al mes de entrenamiento
    report = Report([DataDriftPreset(), DataSummaryPreset()])
    result = report.run(
        Dataset.from_pandas(current[COLUMNS], data_definition=DEFINITION),
        Dataset.from_pandas(reference[COLUMNS], data_definition=DEFINITION),
    )
    drift = extract_drift(result.dict())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORTS_DIR / f"evidently_{month_str(year, month)}_v{mv.version}.html"
    result.save_html(str(html_path))

    row = {"month": date(year, month, 1), "model_version": int(mv.version),
           "rows_raw": stats["rows_raw"], "rows_clean": stats["rows_clean"],
           "filtered_share": stats["filtered_share"], "missing_share": stats["missing_share"],
           "rmse": float(rmse), "mae": float(mae), **drift}

    with psycopg2.connect(MONITORING_DB_URI) as conn, conn.cursor() as cur:
        cur.execute(UPSERT, row)
    print("Guardado en PostgreSQL:", {k: v for k, v in row.items() if k != "month"})

    mlflow.set_experiment(MONITORING_EXPERIMENT)
    with mlflow.start_run(run_name=f"monitoring-{month_str(year, month)}"):
        mlflow.log_params({"month": month_str(year, month), "model_version": mv.version,
                           "reference_month": mv.tags["train_month"]})
        mlflow.log_metrics({k: v for k, v in row.items()
                            if k not in ("month", "model_version") and v is not None})
        mlflow.log_artifact(str(html_path), artifact_path="evidently")
    print(f"Informe de Evidently subido a MLflow ({MONITORING_EXPERIMENT})")


if __name__ == "__main__":
    args = parse_args("Monitorizacion")
    monitor(args.year, args.month)
