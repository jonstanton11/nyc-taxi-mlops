FROM apache/airflow:3.3.1

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

USER airflow
# Entorno aparte para el pipeline, para no mezclar sus librerias con las de Airflow
COPY requirements-train.txt /tmp/requirements-train.txt
RUN python -m venv /home/airflow/train-venv \
 && PIP_USER=false /home/airflow/train-venv/bin/pip install --no-cache-dir -r /tmp/requirements-train.txt

# Carpeta de datos: el volumen airflow_data hereda este propietario (airflow)
RUN mkdir -p /opt/airflow/data
