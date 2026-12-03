import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "/opt/airflow/data"))
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
REPORTS_DIR = DATA_DIR / "reports"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT = "nyc-taxi-experiment"
MONITORING_EXPERIMENT = "nyc-taxi-monitoring"
MODEL_NAME = "nyc-taxi-prediction"
ALIAS = "best"

API_URL = os.getenv("API_URL", "http://api:8000")
MONITORING_DB_URI = os.getenv("MONITORING_DB_URI", "")

SOURCE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_{year}-{month:02d}.parquet"


def month_str(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def months_from(year: int, month: int, n: int) -> list[tuple[int, int]]:
    out = [(year, month)]
    for _ in range(n - 1):
        out.append(next_month(*out[-1]))
    return out


def raw_path(year: int, month: int) -> Path:
    return RAW_DIR / f"green_{month_str(year, month)}.parquet"


def clean_path(year: int, month: int) -> Path:
    return CLEAN_DIR / f"green_{month_str(year, month)}.parquet"


def stats_path(year: int, month: int) -> Path:
    return CLEAN_DIR / f"green_{month_str(year, month)}.quality.json"


def parse_args(description: str, with_months: bool = False):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    if with_months:
        parser.add_argument("--months", type=int, default=1,
                            help="Cuantos meses procesar a partir de year-month")
    return parser.parse_args()
