"""Orquestacion: Ingesta -> Limpieza -> Train -> Deploy (MLflow @best + recarga de la API)."""
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

RUN = "cd /opt/airflow/scripts && /home/airflow/train-venv/bin/python -m pipeline."
YM = " --year {{ params.year }} --month {{ params.month }}"

with DAG(
    dag_id="nyc_taxi_training",
    description="Entrena con year-month, valida con el mes siguiente y despliega si mejora",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "year": Param(2021, type="integer"),
        "month": Param(1, type="integer", minimum=1, maximum=12),
    },
    tags=["mlops", "training"],
) as dag:
    ingesta = BashOperator(task_id="ingesta", bash_command=RUN + "ingest" + YM + " --months 2")
    limpieza = BashOperator(task_id="limpieza", bash_command=RUN + "clean" + YM + " --months 2")
    train = BashOperator(task_id="train", bash_command=RUN + "train" + YM)
    deploy = BashOperator(task_id="deploy", bash_command=RUN + "deploy")

    ingesta >> limpieza >> train >> deploy
