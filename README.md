# NYC Taxi · stack MLOps

Predicción de la duración de trayectos de taxi verde de Nueva York, con:

- **Airflow**: DAG `nyc_taxi_training` (ingesta → limpieza → train → deploy) y DAG `nyc_taxi_monitoring` (ingesta → limpieza → monitoring).
- **MLflow**: tracking y registro de modelos (alias `@best`). Backend en PostgreSQL y artefactos en MinIO.
- **FastAPI**: API de inferencia con el modelo `models:/nyc-taxi-prediction@best`.
- **Evidently + PostgreSQL + Grafana**: calidad del dato, data drift y rendimiento del modelo.
- **GitHub Actions**: tests y build de imágenes en cada push.

## Arranque

```bash
cp .env.example .env        # y cambia las contraseñas
docker compose up -d --build
```

| Servicio | URL (por túnel SSH) |
| --- | --- |
| Airflow | http://localhost:8080 |
| MLflow | http://localhost:5000 |
| API | http://localhost:8000/docs |
| Grafana | http://localhost:3000 |
| Consola de MinIO | http://localhost:9001 |

`api/requirements.txt` debe tener las mismas versiones que el entorno `train-venv` de Airflow:

```bash
docker compose exec airflow /home/airflow/train-venv/bin/pip freeze \
  | grep -iE "^(mlflow|scikit-learn|xgboost|pandas|numpy|scipy|cloudpickle)==" > api/requirements.txt
printf "fastapi\nuvicorn[standard]\n" >> api/requirements.txt
docker compose up -d --build api
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```
