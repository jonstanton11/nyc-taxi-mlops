"""Limpieza: duracion en minutos, filtro de 1 a 60 min, tipos fijos y estadisticas de calidad."""
import json

import pandas as pd

from pipeline.config import CLEAN_DIR, month_str, months_from, parse_args, raw_path, clean_path, stats_path
from pipeline.features import RAW_FEATURES, TARGET


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET] = (df.lpep_dropoff_datetime - df.lpep_pickup_datetime).dt.total_seconds() / 60
    df = df[(df[TARGET] >= 1) & (df[TARGET] <= 60)]
    df = df.dropna(subset=RAW_FEATURES)
    out = pd.DataFrame({
        "pickup_datetime": df.lpep_pickup_datetime,
        "PULocationID": df["PULocationID"].astype("int64"),
        "DOLocationID": df["DOLocationID"].astype("int64"),
        "trip_distance": df["trip_distance"].astype("float64"),
        TARGET: df[TARGET].astype("float64"),
    })
    return out.reset_index(drop=True)


def quality_stats(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    rows_raw = len(raw)
    return {
        "rows_raw": rows_raw,
        "rows_clean": len(clean),
        "filtered_share": 1 - len(clean) / rows_raw if rows_raw else None,
        "missing_share": float(raw[RAW_FEATURES].isna().mean().mean()) if rows_raw else None,
    }


def clean(year: int, month: int) -> None:
    raw = pd.read_parquet(raw_path(year, month))
    df = clean_dataframe(raw)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(clean_path(year, month), index=False)
    stats = quality_stats(raw, df)
    stats_path(year, month).write_text(json.dumps(stats))
    print(f"{month_str(year, month)}: {stats['rows_raw']:,} -> {stats['rows_clean']:,} viajes "
          f"(descartados {stats['filtered_share']:.1%}, nulos {stats['missing_share']:.2%})")


if __name__ == "__main__":
    args = parse_args("Limpieza de datos", with_months=True)
    for y, m in months_from(args.year, args.month, args.months):
        clean(y, m)
