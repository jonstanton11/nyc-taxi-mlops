import pandas as pd

from pipeline.clean import clean_dataframe, quality_stats


def _raw():
    pickup = pd.to_datetime(["2021-01-01 10:00"] * 4)
    minutes = [0.5, 10, 70, 20]
    return pd.DataFrame({
        "lpep_pickup_datetime": pickup,
        "lpep_dropoff_datetime": pickup + pd.to_timedelta(minutes, unit="m"),
        "PULocationID": [1, 43, 2, 5],
        "DOLocationID": [1, 151, 2, None],
        "trip_distance": [0.1, 1.01, 20.0, 3.0],
    })


def test_clean_keeps_trips_between_1_and_60_minutes_without_nulls():
    df = clean_dataframe(_raw())
    assert len(df) == 1
    assert df.loc[0, "duration"] == 10
    assert df["PULocationID"].dtype == "int64"
    assert df["trip_distance"].dtype == "float64"


def test_quality_stats():
    raw = _raw()
    stats = quality_stats(raw, clean_dataframe(raw))
    assert stats["rows_raw"] == 4
    assert stats["rows_clean"] == 1
    assert stats["filtered_share"] == 0.75
    assert round(stats["missing_share"], 4) == round(1 / 12, 4)
