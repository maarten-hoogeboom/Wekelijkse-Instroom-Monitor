import polars as pl
from wim_framework.schema import KEY_DTYPES, reject_rows, validate_result


class ConversionRateSchema:
    REQUIRED_COLUMNS = {**KEY_DTYPES, "p_estimated": pl.Float64, "p_var": pl.Float64}

    @classmethod
    def validate(cls, df, group_columns=()):
        df = validate_result(df, {"p_estimated": pl.Float64, "p_var": pl.Float64},
                             group_columns, name="conversion_rates")
        reject_rows(df, pl.col("p_estimated") > 1, "p_estimated moet tussen 0 en 1 liggen")
        # Voor een willekeurige kans P in [0, 1]: Var(P) <= E(P)(1-E(P)).
        reject_rows(df,
                    pl.col("p_var") > pl.col("p_estimated") * (1 - pl.col("p_estimated")) + 1e-12,
                    "p_var is te groot voor een kansvariabele met deze p_estimated")
        return df


def validate_conversion_rates(df, group_columns=()):
    return ConversionRateSchema.validate(df, group_columns)
