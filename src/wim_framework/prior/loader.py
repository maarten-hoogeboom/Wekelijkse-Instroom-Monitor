from pathlib import Path
import polars as pl

from wim_framework.corebestand import validate_corebestand, validate_wim_corebestand
from wim_framework.schema import cast_columns, ensure_unique, reject_rows
from .schema import validate_prior, validate_trackgroups


MAPPING_DTYPES = {
    "program_id": pl.Int64,
    "fixus": pl.Boolean,
    "track_id_type": pl.String,
    "track_id": pl.String,
    "trackgroup_id": pl.String,
}


def validate_mapping(mapping: pl.DataFrame) -> pl.DataFrame:
    mapping = cast_columns(mapping, MAPPING_DTYPES, name="id_mapping")
    mapping = mapping.select(list(MAPPING_DTYPES)).unique()
    for column in ("track_id_type", "track_id", "trackgroup_id"):
        reject_rows(mapping, pl.col(column).str.strip_chars() == "",
                    f"id_mapping: {column} mag niet leeg zijn")
    ensure_unique(mapping, ["program_id", "fixus", "track_id_type", "track_id"],
                  name="id_mapping; een alias mag niet bij meerdere trackgroepen horen")
    types = mapping.group_by("program_id", "fixus").agg(
        pl.col("track_id_type").n_unique().alias("n_types")
    )
    if types.filter(pl.col("n_types") > 1).height:
        raise ValueError("Een (program_id, fixus) mag maar één track_id_type hebben")
    return mapping


def prior_to_track_tables(prior: pl.DataFrame, group_columns=()) -> tuple[pl.DataFrame, pl.DataFrame]:
    prior = validate_prior(prior, group_columns)
    normalized = (
        prior.with_columns(pl.col("track_id").str.split(";").alias("_track_ids"))
        .with_columns(pl.col("_track_ids").list.first().alias("trackgroup_id"))
    )
    # Behoud ook custom dimensies en metadata uit het prior-bestand.
    trackgroups = validate_trackgroups(
        normalized.drop("track_id", "track_id_type", "_track_ids"), group_columns
    )
    mapping = validate_mapping(
        normalized.explode("_track_ids").select(
            "program_id", "fixus", "track_id_type", "trackgroup_id",
            pl.col("_track_ids").alias("track_id"),
        )
    )
    return trackgroups, mapping


def load_prior_tables(path: str | Path, group_columns=()) -> tuple[pl.DataFrame, pl.DataFrame]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prior-bestand niet gevonden: {path}")
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pl.read_excel(path)
    elif suffix == ".csv":
        df = pl.read_csv(path)
    elif suffix == ".parquet":
        df = pl.read_parquet(path)
    else:
        raise ValueError(f"Ongesteund prior-formaat: {suffix}")
    # Ook een reeds genormaliseerd prior-bestand is toegestaan.
    if "trackgroup_id" in df.columns and "track_id" not in df.columns:
        return validate_trackgroups(df, group_columns), pl.DataFrame(schema=MAPPING_DTYPES)
    return prior_to_track_tables(df, group_columns)


def add_trackgroup_id(core: pl.DataFrame, tracks: pl.DataFrame, group_columns=()) -> pl.DataFrame:
    """Koppel aliases over studiejaren heen; niet-gematchte rijen vallen af.

    De mapping moet over de gebruikte jaren stabiel zijn. Bij een gewijzigde
    canonieke groep voor dezelfde alias volgt een expliciete foutmelding.
    fixus is onderdeel van de koppelsleutel.
    """
    core = validate_corebestand(core, group_columns)
    if "trackgroup_id" in core.columns:
        raise ValueError("Corebestand heeft al een trackgroup_id; valideer het rechtstreeks")
    if "_wim_track_key" in core.columns:
        raise ValueError("_wim_track_key is gereserveerd voor de trackkoppeling")
    mapping = validate_mapping(tracks)
    types = mapping["track_id_type"].unique().sort().to_list()
    if missing := set(types) - set(core.columns):
        raise ValueError(f"track_id_type verwijst naar ontbrekende corekolommen: {sorted(missing)}")
    if not types:
        return validate_wim_corebestand(
            core.head(0).with_columns(pl.lit(None, dtype=pl.String).alias("trackgroup_id")),
            group_columns,
        )
    parts = []
    for column in types:
        part_mapping = mapping.filter(pl.col("track_id_type") == column).select(
            "program_id", "fixus", "trackgroup_id",
            pl.col("track_id").alias("_wim_track_key"),
        )
        parts.append(
            core.with_columns(pl.col(column).cast(pl.String).alias("_wim_track_key"))
            .join(part_mapping, on=["program_id", "fixus", "_wim_track_key"],
                  how="inner", validate="m:1")
            .drop("_wim_track_key")
        )
    return validate_wim_corebestand(pl.concat(parts), group_columns)
