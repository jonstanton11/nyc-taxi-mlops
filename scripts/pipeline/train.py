"""Train: entrena la pipeline con el mes indicado, valida con el siguiente y registra el modelo."""
import cloudpickle
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from pipeline import features
from pipeline.config import (EXPERIMENT, MLFLOW_TRACKING_URI, MODEL_NAME, clean_path, month_str,
                             next_month, parse_args)
from pipeline.features import RAW_FEATURES, TARGET, prepare_features

# Guarda prepare_features DENTRO del modelo (por valor), asi la API no necesita este paquete
cloudpickle.register_pickle_by_value(features)

PARAMS = {
    "learning_rate": 0.09585355369315604,
    "max_depth": 30,
    "min_child_weight": 1.060597050922164,
    "objective": "reg:squarederror",
    "reg_alpha": 0.018060244040060163,
    "reg_lambda": 0.011658731377413597,
    "random_state": 42,
    "n_estimators": 30,
}


def build_pipeline():
    return make_pipeline(
        FunctionTransformer(prepare_features),
        DictVectorizer(),
        xgb.XGBRegressor(**PARAMS),
    )


def train(year: int, month: int) -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    vy, vm = next_month(year, month)
    df_train = pd.read_parquet(clean_path(year, month))
    df_val = pd.read_parquet(clean_path(vy, vm))
    X_train, y_train = df_train[RAW_FEATURES], df_train[TARGET].values
    X_val, y_val = df_val[RAW_FEATURES], df_val[TARGET].values

    with mlflow.start_run(run_name=f"train-{month_str(year, month)}") as run:
        mlflow.log_params(PARAMS)
        mlflow.log_params({"train_month": month_str(year, month), "val_month": month_str(vy, vm)})

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        rmse = root_mean_squared_error(y_val, pipeline.predict(X_val))
        mlflow.log_metric("rmse", rmse)
        print(f"RMSE validacion ({month_str(vy, vm)}): {rmse:.4f}")

        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
            input_example=X_val.head(3),
        )

    client = mlflow.MlflowClient()
    mv = mlflow.register_model(model_info.model_uri, MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, mv.version, "rmse", str(rmse))
    client.set_model_version_tag(MODEL_NAME, mv.version, "run_id", run.info.run_id)
    client.set_model_version_tag(MODEL_NAME, mv.version, "train_month", month_str(year, month))
    print(f"Registrada {MODEL_NAME} version {mv.version}")
    return mv.version


if __name__ == "__main__":
    args = parse_args("Entrenamiento")
    train(args.year, args.month)
