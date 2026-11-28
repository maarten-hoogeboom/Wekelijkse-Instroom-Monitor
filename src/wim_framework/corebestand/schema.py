"""Tellingen per week en status; extra instellingskolommen zijn toegestaan."""

import polars as pl
from wim_framework.schema import (
    cast_columns, reject_rows, validate_dimensions,
)


class CorebestandSchema:
    """Input vóór de koppeling met canonieke trackgroepen.

    origin, institution_id en type_he zijn optionele standaardkolommen.
    Alleen profile.group_columns bepaalt welke extra dimensies worden gebruikt.
    Niet-geconfigureerde dimensies worden in de modellen geaggregeerd.
    """

    REQUIRED_COLUMNS = {
        "vcode": pl.Int64,
        "study_year": pl.Int64,
        "program_id": pl.Int64,
        "fixus": pl.Boolean,
        "status": pl.String,
        "count": pl.Int64,
    }
    OPTIONAL_COLUMNS = {
        "institution_id": pl.String,
        "type_he": pl.String,
        "origin": pl.String,
    }
    STATUSES = ["enrolled", "requested", "withdrawn"]

    @classmethod
    def validate(cls, df: pl.DataFrame, group_columns=()) -> pl.DataFrame:
        df = cast_columns(df, cls.REQUIRED_COLUMNS, name="corebestand")
        present = {c: t for c, t in cls.OPTIONAL_COLUMNS.items() if c in df.columns}
        df = cast_columns(df, present, name="corebestand", allow_null=True)
        validate_dimensions(df, group_columns, name="corebestand")
        reject_rows(df, ~pl.col("vcode").is_between(1, 55), "vcode moet 1 t/m 55 zijn")
        reject_rows(df, pl.col("study_year") < 2000, "study_year moet >= 2000 zijn")
        reject_rows(df, pl.col("count") < 0, "count mag niet negatief zijn")
        reject_rows(df, ~pl.col("status").is_in(cls.STATUSES),
                    "status moet enrolled, requested of withdrawn zijn")
        if "type_he" in df.columns:
            reject_rows(df, ~pl.col("type_he").is_in(["B", "M"]), "type_he moet B of M zijn")
        if "origin" in df.columns:
            reject_rows(df, ~pl.col("origin").is_in(["NL", "EEA", "nonEEA"]),
                        "origin moet NL, EEA of nonEEA zijn")
        if "trackgroup_id" in cls.REQUIRED_COLUMNS:
            reject_rows(df, pl.col("trackgroup_id").str.strip_chars() == "",
                        "trackgroup_id mag niet leeg zijn")
        return df


class WIMCorebestandSchema(CorebestandSchema):
    """Corebestand na koppeling met het prior-bestand."""

    REQUIRED_COLUMNS = {**CorebestandSchema.REQUIRED_COLUMNS, "trackgroup_id": pl.String}


def validate_corebestand(df: pl.DataFrame, group_columns=()) -> pl.DataFrame:
    return CorebestandSchema.validate(df, group_columns)


def validate_wim_corebestand(df: pl.DataFrame, group_columns=()) -> pl.DataFrame:
    return WIMCorebestandSchema.validate(df, group_columns)
