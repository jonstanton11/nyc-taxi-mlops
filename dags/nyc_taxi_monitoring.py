"""Monitorizacion de un mes: Ingesta -> Limpieza -> Monitoring (Evidently -> PostgreSQL -> Grafana)."""
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

RUN = "cd /opt/airflow/scripts && /home/airflow/train-venv/bin/python -m pipeline."
YM = " --year {{ params.year }} --month {{ params.month }}"

with DAG(
    dag_id="nyc_taxi_monitoring",
    description="Calidad del dato, data drift y rendimiento de @best para un mes",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "year": Param(2021, type="integer"),
        "month": Param(2, type="integer", minimum=1, maximum=12),
    },
    tags=["mlops", "monitoring"],
) as dag:
    ingesta = BashOperator(task_id="ingesta", bash_command=RUN + "ingest" + YM)
    limpieza = BashOperator(task_id="limpieza", bash_command=RUN + "clean" + YM)
    monitoring = BashOperator(task_id="monitoring", bash_command=RUN + "monitor" + YM)

    ingesta >> limpieza >> monitoring
