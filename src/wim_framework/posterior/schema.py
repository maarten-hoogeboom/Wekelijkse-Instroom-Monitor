import polars as pl
from wim_framework.schema import KEY_DTYPES, validate_result


class PosteriorSchema:
    REQUIRED_COLUMNS = {**KEY_DTYPES, "posterior_mean": pl.Float64, "posterior_var": pl.Float64}

    @classmethod
    def validate(cls, df, group_columns=()):
        return validate_result(df, {
            "posterior_mean": pl.Float64, "posterior_var": pl.Float64,
        }, group_columns, name="posterior")


def validate_posterior(df, group_columns=()):
    return PosteriorSchema.validate(df, group_columns)
