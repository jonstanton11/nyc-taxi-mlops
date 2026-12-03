import pandas as pd

# Columnas en crudo que recibe el modelo (y la API)
RAW_FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "duration"


def prepare_features(df):
    """Datos crudos -> diccionarios para el DictVectorizer. Va dentro de la pipeline del modelo."""
    df = pd.DataFrame(df)
    pu_do = df["PULocationID"].astype(str) + "_" + df["DOLocationID"].astype(str)
    features = pd.DataFrame({"PU_DO": pu_do, "trip_distance": df["trip_distance"].astype(float)})
    return features.to_dict(orient="records")
