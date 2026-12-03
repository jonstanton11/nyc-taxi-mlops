import pandas as pd

from pipeline.features import RAW_FEATURES, prepare_features


def test_prepare_features_combines_zones():
    df = pd.DataFrame({"PULocationID": [43, 7], "DOLocationID": [151, 7], "trip_distance": [1.01, 3]})
    assert prepare_features(df) == [
        {"PU_DO": "43_151", "trip_distance": 1.01},
        {"PU_DO": "7_7", "trip_distance": 3.0},
    ]


def test_raw_features_are_the_api_inputs():
    assert RAW_FEATURES == ["PULocationID", "DOLocationID", "trip_distance"]
