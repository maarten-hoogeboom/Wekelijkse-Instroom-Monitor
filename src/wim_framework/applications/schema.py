import polars as pl
from wim_framework.schema import KEY_DTYPES, validate_result


class ApplicationsSchema:
    REQUIRED_COLUMNS = {
        **KEY_DTYPES,
        "application_count": pl.Float64,
        "application_var": pl.Float64,
    }

    @classmethod
    def validate(cls, df, group_columns=()):
        return validate_result(df, {
            "application_count": pl.Float64, "application_var": pl.Float64,
        }, group_columns, name="applications")


def validate_applications(df, group_columns=()):
    return ApplicationsSchema.validate(df, group_columns)
