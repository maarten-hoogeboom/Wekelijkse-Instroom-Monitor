"""Gedeelde validatie en configureerbare groepssleutels."""

from collections.abc import Sequence
import polars as pl


BASE_GROUP_COLUMNS = ["study_year", "program_id", "trackgroup_id", "fixus"]
BASE_KEY_COLUMNS = [*BASE_GROUP_COLUMNS, "vcode"]

RESERVED_GROUP_COLUMNS = {
    *BASE_KEY_COLUMNS,
    "status", "count", "application_count", "application_var",
    "p_estimated", "p_var", "model_prediction_mean", "model_prediction_var",
    "prior_mean", "prior_var", "posterior_mean", "posterior_var",
    "prediction_available",
}

KEY_DTYPES = {
    "study_year": pl.Int64,
    "program_id": pl.Int64,
    "trackgroup_id": pl.String,
    "fixus": pl.Boolean,
    "vcode": pl.Int64,
}


def normalize_group_columns(group_columns: Sequence[str] = ()) -> list[str]:
    """Extra dimensies; er zijn geen hardcoded studenttype-kolommen."""
    if isinstance(group_columns, str) or not isinstance(group_columns, Sequence):
        raise ValueError("group_columns moet een lijst of tuple van kolomnamen zijn")
    columns = list(group_columns)
    if any(not isinstance(c, str) or not c.strip() for c in columns):
        raise ValueError("group_columns bevat een ongeldige kolomnaam")
    if len(columns) != len(set(columns)):
        raise ValueError("group_columns mag geen dubbele kolommen bevatten")
    if invalid := set(columns) & RESERVED_GROUP_COLUMNS:
        raise ValueError(f"Deze kolommen zijn geen extra groepsdimensies: {sorted(invalid)}")
    return columns


def group_keys(group_columns: Sequence[str] = ()) -> list[str]:
    return [*BASE_GROUP_COLUMNS, *normalize_group_columns(group_columns)]


def prediction_keys(group_columns: Sequence[str] = ()) -> list[str]:
    return [*group_keys(group_columns), "vcode"]


def require_columns(df: pl.DataFrame, columns, *, name: str) -> None:
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"{name} moet een Polars DataFrame zijn")
    if missing := set(columns) - set(df.columns):
        raise ValueError(f"Verplichte kolommen ontbreken in {name}: {sorted(missing)}")


def require_non_null(df: pl.DataFrame, columns, *, name: str) -> None:
    invalid = [c for c in columns if df[c].null_count() > 0]
    if invalid:
        raise ValueError(f"Nullwaarden in {name}: {invalid}")


def cast_columns(df: pl.DataFrame, dtypes: dict, *, name: str,
                 allow_null: bool = False) -> pl.DataFrame:
    require_columns(df, dtypes, name=name)
    if not allow_null:
        require_non_null(df, dtypes, name=name)

    for column, dtype in dtypes.items():
        source_dtype = df.schema[column]
        # Polars kan floats naar integers trunceren. Dat is hier geen validatie.
        if dtype == pl.Int64 and source_dtype.is_float():
            bad = df.filter(
                pl.col(column).is_not_null()
                & (~pl.col(column).is_finite()
                   | (pl.col(column) != pl.col(column).floor()))
            )
            if bad.height:
                raise ValueError(f"{name}.{column} moet gehele getallen bevatten")

        if dtype == pl.Boolean and source_dtype != pl.Boolean:
            if not source_dtype.is_integer():
                raise ValueError(f"{name}.{column} moet Boolean of integer 0/1 zijn")
            if df.filter(~pl.col(column).is_in([0, 1])).height:
                raise ValueError(f"{name}.{column} moet Boolean of integer 0/1 zijn")

        try:
            df = df.with_columns(pl.col(column).cast(dtype, strict=True))
        except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
            raise ValueError(f"Ongeldig datatype voor {name}.{column}: verwacht {dtype}") from exc

        if dtype == pl.Float64:
            if df.filter(pl.col(column).is_not_null() & ~pl.col(column).is_finite()).height:
                raise ValueError(f"{name}.{column} moet eindige waarden bevatten")
    return df


def reject_rows(df: pl.DataFrame, condition: pl.Expr, message: str) -> None:
    if df.filter(condition.fill_null(False)).height:
        raise ValueError(message)


def ensure_unique(df: pl.DataFrame, keys: list[str], *, name: str) -> None:
    duplicates = df.group_by(keys).len().filter(pl.col("len") > 1)
    if duplicates.height:
        sample = duplicates.head(5).to_dicts()
        raise ValueError(f"{name}: sleutels {keys} moeten uniek zijn. Voorbeelden: {sample}")


def validate_dimensions(df: pl.DataFrame, group_columns=(), *, name: str) -> list[str]:
    columns = normalize_group_columns(group_columns)
    require_columns(df, columns, name=name)
    require_non_null(df, columns, name=name)
    # Groepsdimensies moeten scalaire waarden zijn, geen lijsten/structs.
    for column in columns:
        dtype = df.schema[column]
        if dtype.is_nested() or dtype == pl.Object:
            raise ValueError(f"{name}.{column} moet een scalaire groepsdimensie zijn")
    return columns


def validate_result(df: pl.DataFrame, metrics: dict, group_columns=(),
                    *, name: str) -> pl.DataFrame:
    df = cast_columns(df, {**KEY_DTYPES, **metrics}, name=name)
    validate_dimensions(df, group_columns, name=name)
    reject_rows(df, pl.col("study_year") < 2000, f"{name}: study_year moet >= 2000 zijn")
    reject_rows(df, ~pl.col("vcode").is_between(1, 55), f"{name}: vcode moet 1 t/m 55 zijn")
    reject_rows(df, pl.col("trackgroup_id").str.strip_chars() == "", f"{name}: lege trackgroup_id")
    for column in metrics:
        reject_rows(df, pl.col(column) < 0, f"{name}: {column} mag niet negatief zijn")
    ensure_unique(df, prediction_keys(group_columns), name=name)
    return df


def require_same_keys(left: pl.DataFrame, right: pl.DataFrame,
                      keys: list[str], *, name: str) -> None:
    """Voorkom dat een inner join stilzwijgend voorspellingen verwijdert."""
    different_types = [c for c in keys if left.schema[c] != right.schema[c]]
    if different_types:
        raise ValueError(f"{name}: verschillende sleuteltypes voor {different_types}")
    left_only = left.select(keys).join(right.select(keys), on=keys, how="anti")
    right_only = right.select(keys).join(left.select(keys), on=keys, how="anti")
    if left_only.height or right_only.height:
        raise ValueError(
            f"{name}: sleutels sluiten niet aan "
            f"({left_only.height} alleen links, {right_only.height} alleen rechts)"
        )
