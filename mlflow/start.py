"""Crea el bucket de artefactos en MinIO (si no existe) y arranca el servidor de MLflow."""
import os
import sys
import time

import boto3

bucket = os.environ.get("MLFLOW_BUCKET", "mlflow")
s3 = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])

for attempt in range(30):
    try:
        existing = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
        if bucket not in existing:
            s3.create_bucket(Bucket=bucket)
            print(f"Bucket '{bucket}' creado en MinIO", flush=True)
        else:
            print(f"Bucket '{bucket}' ya existe", flush=True)
        break
    except Exception as e:  # MinIO todavia arrancando
        print(f"Esperando a MinIO ({attempt + 1}/30): {e}", flush=True)
        time.sleep(2)
else:
    sys.exit("No se pudo conectar con MinIO")

os.execvp("mlflow", [
    "mlflow", "server",
    "--backend-store-uri", os.environ["MLFLOW_BACKEND_URI"],
    "--artifacts-destination", f"s3://{bucket}",
    "--host", "0.0.0.0",
    "--port", "5000",
    "--workers", "1",
    "--allowed-hosts", "mlflow,mlflow:5000,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000",
])
