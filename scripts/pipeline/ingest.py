"""Ingesta: descarga los viajes de taxi verde de NYC TLC y los guarda en crudo."""
import pandas as pd

from pipeline.config import RAW_DIR, SOURCE_URL, month_str, months_from, parse_args, raw_path


def ingest(year: int, month: int) -> None:
    path = raw_path(year, month)
    if path.exists():
        print(f"{month_str(year, month)}: ya descargado ({path})")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(SOURCE_URL.format(year=year, month=month))
    df.to_parquet(path, index=False)
    print(f"{month_str(year, month)}: {len(df):,} viajes descargados -> {path}")


if __name__ == "__main__":
    args = parse_args("Ingesta de datos", with_months=True)
    for y, m in months_from(args.year, args.month, args.months):
        ingest(y, m)
