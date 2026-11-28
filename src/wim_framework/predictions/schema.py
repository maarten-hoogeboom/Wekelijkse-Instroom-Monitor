import polars as pl
from wim_framework.schema import KEY_DTYPES, validate_result


class ModelPredictionSchema:
    REQUIRED_COLUMNS = {
        **KEY_DTYPES,
        "model_prediction_mean": pl.Float64,
        "model_prediction_var": pl.Float64,
    }

    @classmethod
    def validate(cls, df, group_columns=()):
        return validate_result(df, {
            "model_prediction_mean": pl.Float64, "model_prediction_var": pl.Float64,
        }, group_columns, name="model_prediction")


def validate_model_prediction(df, group_columns=()):
    return ModelPredictionSchema.validate(df, group_columns)
