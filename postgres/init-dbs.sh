#!/bin/bash
# Se ejecuta solo la primera vez que arranca Postgres (volumen pg_data vacio).
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
  CREATE USER mlops WITH PASSWORD '$MLOPS_DB_PASSWORD';
  CREATE USER grafana WITH PASSWORD '$GRAFANA_DB_PASSWORD';
  CREATE DATABASE airflow OWNER mlops;
  CREATE DATABASE mlflow OWNER mlops;
  CREATE DATABASE monitoring OWNER mlops;
EOSQL

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname monitoring <<-EOSQL
  GRANT CONNECT ON DATABASE monitoring TO grafana;
  GRANT USAGE ON SCHEMA public TO grafana;
  ALTER DEFAULT PRIVILEGES FOR ROLE mlops IN SCHEMA public GRANT SELECT ON TABLES TO grafana;
  SET ROLE mlops;
  CREATE TABLE IF NOT EXISTS monitoring_metrics (
    month               date        NOT NULL,
    model_version       integer     NOT NULL,
    rows_raw            integer,
    rows_clean          integer,
    filtered_share      double precision,
    missing_share       double precision,
    drifted_columns     integer,
    drifted_share       double precision,
    drift_trip_distance double precision,
    drift_prediction    double precision,
    rmse                double precision,
    mae                 double precision,
    created_at          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (month, model_version)
  );
EOSQL
