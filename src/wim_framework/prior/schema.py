"""Priors in aantallen studenten: prior_mean en prior_var (variantie, geen SD)."""

import polars as pl
from wim_framework.schema import (
    cast_columns, reject_rows, ensure_unique, validate_dimensions, group_keys,
)


PRIOR_DTYPES = {
    "study_year": pl.Int64,
    "program_id": pl.Int64,
    "fixus": pl.Boolean,
    "prior_mean": pl.Float64,
    "prior_var": pl.Float64,
}
METADATA_DTYPES = {
    "type_he": pl.String,
    "faculty": pl.String,
    "program": pl.String,
    "track": pl.String,
}


def validate_common(df, required, group_columns, name):
    df = cast_columns(df, required, name=name)
    metadata = {c: t for c, t in METADATA_DTYPES.items() if c in df.columns}
    df = cast_columns(df, metadata, name=name, allow_null=True)
    validate_dimensions(df, group_columns, name=name)
    reject_rows(df, pl.col("study_year") < 2000, f"{name}: study_year moet >= 2000 zijn")
    reject_rows(df, pl.col("prior_mean") < 0, f"{name}: prior_mean moet >= 0 zijn")
    reject_rows(df, pl.col("prior_var") <= 0, f"{name}: prior_var moet > 0 zijn")
    if "type_he" in df.columns:
        reject_rows(df, ~pl.col("type_he").is_in(["B", "M"]), f"{name}: type_he moet B of M zijn")
    return df


class PriorTabel:
    """Een priorregel met één of meer alias-ID's, gescheiden door puntkomma's.

    Extra groepsdimensies blijven behouden. De eerste alias is canoniek.
    """

    REQUIRED_COLUMNS = {
        **PRIOR_DTYPES,
        "track_id_type": pl.String,
        "track_id": pl.String,
    }

    @classmethod
    def validate(cls, df, group_columns=()):
        df = validate_common(df, cls.REQUIRED_COLUMNS, group_columns, "prior")
        # Geen lege ID's, spaties, tabs of lege aliasdelen.
        reject_rows(df, ~pl.col("track_id").str.contains(r"^[^;\s]+(;[^;\s]+)*$"),
                    "track_id moet ID's bevatten gescheiden door ;, zonder whitespace")
        reject_rows(df, pl.col("track_id_type").str.strip_chars() == "",
                    "track_id_type mag niet leeg zijn")
        keys = ["study_year", "program_id", "fixus", *group_columns,
                "track_id_type", "track_id"]
        ensure_unique(df, keys, name="prior")
        return df


class TrackGroups:
    """Genormaliseerde priors met één rij per groep, zonder vcode.

    Voor extra dimensies moeten de priors op hetzelfde niveau staan als de
    modelvoorspellingen. Een trackprior wordt niet naar subgroepen uitgezonden.
    """

    REQUIRED_COLUMNS = {**PRIOR_DTYPES, "trackgroup_id": pl.String}

    @classmethod
    def validate(cls, df, group_columns=()):
        df = validate_common(df, cls.REQUIRED_COLUMNS, group_columns, "trackgroups")
        reject_rows(df, pl.col("trackgroup_id").str.strip_chars() == "",
                    "trackgroup_id mag niet leeg zijn")
        if "vcode" in df.columns:
            raise ValueError("TrackGroups bevat één prior per groep; vcode hoort hier niet in")
        ensure_unique(df, group_keys(group_columns), name="trackgroups")
        return df


def validate_prior(df, group_columns=()):
    return PriorTabel.validate(df, group_columns)


def validate_trackgroups(df, group_columns=()):
    return TrackGroups.validate(df, group_columns)
