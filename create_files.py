from __future__ import annotations

import argparse
from pathlib import Path


def create_file(path: str | Path, content: str, *, overwrite: bool = True) -> None:
    """Create a UTF-8 file, creating its parent directories if necessary."""
    path = Path(path)
    if path.exists() and not overwrite:
        print(f"- Kept existing: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    print(f"✓ Created: {path}")


files = {
    "src/wim_framework/__init__.py": r'''
"""WIM forecasting framework."""

__version__ = "0.2.0"
''',

    # ============================================================
    # SHARED DATA CONTRACTS
    # ============================================================
    "src/wim_framework/schema.py": r'''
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
''',

    # ============================================================
    # COREBESTAND
    # ============================================================
    "src/wim_framework/corebestand/__init__.py": r'''
from .schema import (
    CorebestandSchema, WIMCorebestandSchema,
    validate_corebestand, validate_wim_corebestand,
)

__all__ = [
    "CorebestandSchema", "WIMCorebestandSchema",
    "validate_corebestand", "validate_wim_corebestand",
]
''',

    "src/wim_framework/corebestand/schema.py": r'''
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
''',

    # ============================================================
    # PRIORS AND TRACK MAPPING
    # ============================================================
    "src/wim_framework/prior/__init__.py": r'''
from .schema import PriorTabel, TrackGroups, validate_prior, validate_trackgroups
from .loader import prior_to_track_tables, load_prior_tables, add_trackgroup_id

__all__ = [
    "PriorTabel", "TrackGroups", "validate_prior", "validate_trackgroups",
    "prior_to_track_tables", "load_prior_tables", "add_trackgroup_id",
]
''',

    "src/wim_framework/prior/schema.py": r'''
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
''',

    "src/wim_framework/prior/loader.py": r'''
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
''',

    # ============================================================
    # LOADERS
    # ============================================================
    "src/wim_framework/data/__init__.py": r'''
from .loaders import BaseLoader, StudielinkLoader, WeeklyCountsLoader

__all__ = ["BaseLoader", "StudielinkLoader", "WeeklyCountsLoader"]
''',

    "src/wim_framework/data/loaders.py": r'''
from abc import ABC, abstractmethod
from pathlib import Path
import polars as pl


class BaseLoader(ABC):
    @abstractmethod
    def load(self, **kwargs) -> pl.DataFrame:
        """Lees data; de framework-pipeline valideert het WIM-contract."""
        raise NotImplementedError


class StudielinkLoader(BaseLoader):
    def load(self, path=None, **reader_options) -> pl.DataFrame:
        if path is None:
            raise ValueError("Een datapad is verplicht")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        readers = {
            ".csv": pl.read_csv,
            ".xlsx": pl.read_excel,
            ".xls": pl.read_excel,
            ".parquet": pl.read_parquet,
        }
        reader = readers.get(path.suffix.lower())
        if reader is None:
            raise ValueError(f"Ongesteund bestandsformaat: {path.suffix}")
        return reader(path, **reader_options)


class WeeklyCountsLoader(StudielinkLoader):
    """Generieke bestandsloader; instellingsspecifieke normalisatie is custom."""
''',

    "src/wim_framework/data/schemas.py": r'''
"""De tabelcontracten zijn Polars-schema's, geen losse Pydantic-rijschemas."""

from wim_framework.corebestand import CorebestandSchema, WIMCorebestandSchema
from wim_framework.applications.schema import ApplicationsSchema
from wim_framework.conversions.schema import ConversionRateSchema
from wim_framework.predictions.schema import ModelPredictionSchema
from wim_framework.posterior.schema import PosteriorSchema

__all__ = [
    "CorebestandSchema", "WIMCorebestandSchema", "ApplicationsSchema",
    "ConversionRateSchema", "ModelPredictionSchema", "PosteriorSchema",
]
''',

    # ============================================================
    # APPLICATIONS
    # ============================================================
    "src/wim_framework/applications/__init__.py": r'''
from .schema import ApplicationsSchema, validate_applications
from .model import BaseApplicationsModel, SimpleApplicationsModel, HierarchicalBayesianApplications
from .forecast import forecast_applications

__all__ = [
    "ApplicationsSchema", "validate_applications", "BaseApplicationsModel",
    "SimpleApplicationsModel", "HierarchicalBayesianApplications", "forecast_applications",
]
''',

    "src/wim_framework/applications/schema.py": r'''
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
''',

    "src/wim_framework/applications/model.py": r'''
from abc import ABC, abstractmethod
import math
import polars as pl

from wim_framework.corebestand import validate_wim_corebestand
from wim_framework.schema import prediction_keys
from .schema import validate_applications


class BaseApplicationsModel(ABC):
    @abstractmethod
    def forecast(self, data: pl.DataFrame, *, group_columns=(), **kwargs) -> pl.DataFrame:
        raise NotImplementedError


class SimpleApplicationsModel(BaseApplicationsModel):
    """Baseline: aantal bekende aanvragen per groep/week.

    Standaard tellen enrolled, requested én withdrawn mee: historische aanvragen.
    application_var = variance_scale * application_count is een eenvoudige
    Poisson-achtige procesvariantie, geen onzekerheid over de gemeten telling.
    Ontbrekende/toekomstige weken worden niet geëxtrapoleerd.
    """

    def __init__(self, statuses=None, variance_scale: float = 1.0):
        if isinstance(statuses, str):
            raise ValueError("statuses moet een lijst zijn, geen string")
        self.statuses = list(statuses) if statuses is not None else [
            "enrolled", "requested", "withdrawn",
        ]
        if not self.statuses or set(self.statuses) - {"enrolled", "requested", "withdrawn"}:
            raise ValueError("Ongeldige application-statussen")
        self.variance_scale = float(variance_scale)
        if not math.isfinite(self.variance_scale) or self.variance_scale < 0:
            raise ValueError("variance_scale moet eindig en >= 0 zijn")

    def forecast(self, data, *, group_columns=(), **kwargs):
        data = validate_wim_corebestand(data, group_columns)
        keys = prediction_keys(group_columns)
        # Conditionele som behoudt groepen met nul relevante aanvragen.
        result = data.group_by(keys).agg(
            pl.when(pl.col("status").is_in(self.statuses))
            .then(pl.col("count").cast(pl.Float64)).otherwise(0.0)
            .sum().alias("application_count")
        ).with_columns(
            (pl.col("application_count") * self.variance_scale).alias("application_var")
        )
        return validate_applications(result, group_columns).sort(keys)


class HierarchicalBayesianApplications(BaseApplicationsModel):
    """Compatibiliteitsklasse; registreer een eigen Bayesian implementatie."""

    def __init__(self, **kwargs):
        self.config = kwargs

    def forecast(self, data, *, group_columns=(), **kwargs):
        validate_wim_corebestand(data, group_columns)
        raise NotImplementedError("Lever een echte Bayesiaanse application-implementatie aan")
''',

    "src/wim_framework/applications/forecast.py": r'''
from .schema import validate_applications
from wim_framework.corebestand import validate_wim_corebestand


def forecast_applications(model, data, *, group_columns=(), **kwargs):
    """Modelobject met forecast(), of een functie met hetzelfde contract."""
    data = validate_wim_corebestand(data, group_columns)
    function = model.forecast if hasattr(model, "forecast") else model
    return validate_applications(function(data, group_columns=group_columns, **kwargs), group_columns)
''',

    # ============================================================
    # CONVERSION RATES
    # ============================================================
    "src/wim_framework/conversions/__init__.py": r'''
from .schema import ConversionRateSchema, validate_conversion_rates
from .model import BaseConversionsModel, BetaBinomialConversions, HierarchicalBinomialConversions
from .forecast import forecast_conversions

__all__ = [
    "ConversionRateSchema", "validate_conversion_rates", "BaseConversionsModel",
    "BetaBinomialConversions", "HierarchicalBinomialConversions", "forecast_conversions",
]
''',

    "src/wim_framework/conversions/schema.py": r'''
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
''',

    "src/wim_framework/conversions/model.py": r'''
from abc import ABC, abstractmethod
import math
import polars as pl

from wim_framework.corebestand import validate_wim_corebestand
from wim_framework.schema import prediction_keys
from .schema import validate_conversion_rates


class BaseConversionsModel(ABC):
    @abstractmethod
    def forecast(self, data: pl.DataFrame, *, group_columns=(), **kwargs) -> pl.DataFrame:
        raise NotImplementedError


class BetaBinomialConversions(BaseConversionsModel):
    """Eenvoudige Beta-Binomial baseline op de huidige statusverdeling.

    Successen = enrolled; trials = som van denominator_statuses.
    a = enrolled + alpha; b = trials - enrolled + beta.
    p_estimated = a / (a+b); p_var = a*b / ((a+b)^2 * (a+b+1)).

    p_var is onzekerheid over P, niet de variantie van een Bernoulli-uitkomst.
    Requested telt hier als nog niet enrolled: deze baseline voorspelt dus niet
    vanzelf de uiteindelijke conversie van nog openstaande aanvragen.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, denominator_statuses=None):
        self.alpha, self.beta = float(alpha), float(beta)
        if any(not math.isfinite(x) or x <= 0 for x in (self.alpha, self.beta)):
            raise ValueError("alpha en beta moeten eindig en > 0 zijn")
        if isinstance(denominator_statuses, str):
            raise ValueError("denominator_statuses moet een lijst zijn")
        self.denominator_statuses = list(denominator_statuses) if denominator_statuses is not None else [
            "enrolled", "requested", "withdrawn",
        ]
        if ("enrolled" not in self.denominator_statuses
                or set(self.denominator_statuses) - {"enrolled", "requested", "withdrawn"}):
            raise ValueError("denominator_statuses moet enrolled bevatten en geldige statussen gebruiken")

    def forecast(self, data, *, group_columns=(), **kwargs):
        data = validate_wim_corebestand(data, group_columns)
        keys = prediction_keys(group_columns)
        result = data.group_by(keys).agg(
            pl.when(pl.col("status") == "enrolled")
            .then(pl.col("count").cast(pl.Float64)).otherwise(0.0).sum().alias("_successes"),
            pl.when(pl.col("status").is_in(self.denominator_statuses))
            .then(pl.col("count").cast(pl.Float64)).otherwise(0.0).sum().alias("_trials"),
        ).with_columns(
            (pl.col("_successes") + self.alpha).alias("_a"),
            (pl.col("_trials") - pl.col("_successes") + self.beta).alias("_b"),
        ).with_columns((pl.col("_a") + pl.col("_b")).alias("_total"))
        result = result.select(
            *keys,
            (pl.col("_a") / pl.col("_total")).alias("p_estimated"),
            (pl.col("_a") * pl.col("_b")
             / (pl.col("_total").pow(2) * (pl.col("_total") + 1))).alias("p_var"),
        )
        return validate_conversion_rates(result, group_columns).sort(keys)


class HierarchicalBinomialConversions(BaseConversionsModel):
    """Compatibiliteitsklasse; geen schijnimplementatie van een hiërarchisch model."""

    def __init__(self, **kwargs):
        self.config = kwargs

    def forecast(self, data, *, group_columns=(), **kwargs):
        validate_wim_corebestand(data, group_columns)
        raise NotImplementedError("Lever een echte hiërarchische conversie-implementatie aan")
''',

    "src/wim_framework/conversions/forecast.py": r'''
from .schema import validate_conversion_rates
from wim_framework.corebestand import validate_wim_corebestand


def forecast_conversions(model, data, *, group_columns=(), **kwargs):
    data = validate_wim_corebestand(data, group_columns)
    function = model.forecast if hasattr(model, "forecast") else model
    return validate_conversion_rates(function(data, group_columns=group_columns, **kwargs), group_columns)
''',

    # ============================================================
    # MODEL PREDICTIONS: APPLICATIONS × CONVERSION RATE
    # ============================================================
    "src/wim_framework/predictions/__init__.py": r'''
from .schema import ModelPredictionSchema, validate_model_prediction
from .combiner import PredictionsCombiner, combine_independent_moments
from .forecast import forecast_predictions

__all__ = [
    "ModelPredictionSchema", "validate_model_prediction", "PredictionsCombiner",
    "combine_independent_moments", "forecast_predictions",
]
''',

    "src/wim_framework/predictions/schema.py": r'''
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
''',

    "src/wim_framework/predictions/combiner.py": r'''
"""Momenten van A*P onder de expliciete aanname dat A en P onafhankelijk zijn."""

import polars as pl
from wim_framework.applications.schema import validate_applications
from wim_framework.conversions.schema import validate_conversion_rates
from wim_framework.schema import prediction_keys, require_same_keys
from .schema import validate_model_prediction


def combine_independent_moments(applications, conversion_rates, *, group_columns=()):
    """Voorspelt het verwachte aantal A*P, niet een extra binomiale realisatie.

    E(A*P) = E(A)*E(P)
    Var(A*P) = Var(A)*Var(P) + Var(A)*E(P)^2 + Var(P)*E(A)^2

    Gedeelde posterior draws/covariantie vereisen een eigen combiner.
    """
    applications = validate_applications(applications, group_columns)
    conversion_rates = validate_conversion_rates(conversion_rates, group_columns)
    keys = prediction_keys(group_columns)
    require_same_keys(applications, conversion_rates, keys, name="applications/conversion_rates")
    joined = applications.select(*keys, "application_count", "application_var").join(
        conversion_rates.select(*keys, "p_estimated", "p_var"),
        on=keys, how="inner", validate="1:1",
    )
    result = joined.select(
        *keys,
        (pl.col("application_count") * pl.col("p_estimated")).alias("model_prediction_mean"),
        (pl.col("application_var") * pl.col("p_var")
         + pl.col("application_var") * pl.col("p_estimated").pow(2)
         + pl.col("p_var") * pl.col("application_count").pow(2)).alias("model_prediction_var"),
    )
    return validate_model_prediction(result, group_columns).sort(keys)


class PredictionsCombiner:
    def combine(self, applications, conversion_rates, *, group_columns=(), **kwargs):
        return combine_independent_moments(applications, conversion_rates, group_columns=group_columns, **kwargs)
''',

    "src/wim_framework/predictions/forecast.py": r'''
from wim_framework.applications.schema import validate_applications
from wim_framework.conversions.schema import validate_conversion_rates
from .schema import validate_model_prediction
from .combiner import combine_independent_moments


def forecast_predictions(applications, conversion_rates, *, group_columns=(), function=None, **kwargs):
    """Input is de twee gevalideerde tussenresultaten, niet de modelobjecten."""
    applications = validate_applications(applications, group_columns)
    conversion_rates = validate_conversion_rates(conversion_rates, group_columns)
    function = function or combine_independent_moments
    result = function(applications, conversion_rates, group_columns=group_columns, **kwargs)
    return validate_model_prediction(result, group_columns)
''',

    # ============================================================
    # POSTERIOR: MODEL PREDICTION + PRIOR
    # ============================================================
    "src/wim_framework/posterior/__init__.py": r'''
from .schema import PosteriorSchema, validate_posterior
from .normal_normal import combine_normal_normal
from .forecast import forecast_posterior

__all__ = ["PosteriorSchema", "validate_posterior", "combine_normal_normal", "forecast_posterior"]
''',

    "src/wim_framework/posterior/schema.py": r'''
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
''',

    "src/wim_framework/posterior/normal_normal.py": r'''
"""Eenvoudige Normal-Normal update op hetzelfde groepsniveau als de prior."""

import polars as pl
from wim_framework.prior.schema import validate_trackgroups
from wim_framework.predictions.schema import validate_model_prediction
from wim_framework.schema import group_keys, prediction_keys
from .schema import validate_posterior


def combine_normal_normal(model_prediction, prior, *, group_columns=()):
    """Maak voor iedere priorgroep vcode 1..55.

    Zonder modelvoorspelling blijft posterior gelijk aan prior.
    Met voorspelling: prior N(mu0, var0), benaderde likelihood N(mu_m, var_m).
    weight = var0 / (var0 + var_m)
    posterior_mean = weight*mu_m + (1-weight)*mu0
    posterior_var = var0*var_m / (var0 + var_m)

    Dit is geen algemene Bayesiaanse fusie van twee posteriors. De modeluitvoer
    mag de hier gebruikte prior niet al bevatten; anders wordt die dubbel geteld.
    Ook updates tussen weken zijn niet onafhankelijk: elke week wordt opnieuw
    met de oorspronkelijke prior gecombineerd, niet met de vorige posterior.
    """
    model_prediction = validate_model_prediction(model_prediction, group_columns)
    prior = validate_trackgroups(prior, group_columns)
    groups = group_keys(group_columns)
    keys = prediction_keys(group_columns)
    for column in groups:
        if model_prediction.schema[column] != prior.schema[column]:
            raise ValueError(f"Model/prior hebben verschillende sleuteltypes voor {column}")
    unmatched = model_prediction.select(groups).unique().join(
        prior.select(groups), on=groups, how="anti",
    )
    if unmatched.height:
        raise ValueError(
            "Geen prior op hetzelfde groepsniveau voor modelvoorspellingen: "
            f"{unmatched.head(5).to_dicts()}"
        )
    protected = {
        "model_prediction_mean", "model_prediction_var", "posterior_mean",
        "posterior_var", "prediction_available", "_wim_weight", "_wim_var_sum",
    }
    if overlap := protected & set(prior.columns):
        raise ValueError(f"Prior bevat gereserveerde resultaatkolommen: {sorted(overlap)}")
    weeks = pl.DataFrame({"vcode": pl.Series(range(1, 56), dtype=pl.Int64)})
    joined = prior.join(weeks, how="cross").join(
        model_prediction.select(*keys, "model_prediction_mean", "model_prediction_var"),
        on=keys, how="left", validate="1:1",
    ).with_columns(
        pl.col("model_prediction_mean").is_not_null().alias("prediction_available"),
        (pl.col("prior_var") + pl.col("model_prediction_var")).alias("_wim_var_sum"),
    ).with_columns(
        (pl.col("prior_var") / pl.col("_wim_var_sum")).alias("_wim_weight"),
    ).with_columns(
        pl.when(pl.col("prediction_available"))
        .then(pl.col("_wim_weight") * pl.col("model_prediction_mean")
              + (1 - pl.col("_wim_weight")) * pl.col("prior_mean"))
        .otherwise(pl.col("prior_mean")).alias("posterior_mean"),
        pl.when(pl.col("prediction_available"))
        .then((pl.col("model_prediction_var") / pl.col("_wim_var_sum")) * pl.col("prior_var"))
        .otherwise(pl.col("prior_var")).alias("posterior_var"),
    ).drop("_wim_var_sum", "_wim_weight")
    # Behoud priormetadata en modelmomenten voor traceerbaarheid.
    return validate_posterior(joined, group_columns).sort(keys)
''',

    "src/wim_framework/posterior/forecast.py": r'''
from wim_framework.predictions.schema import validate_model_prediction
from wim_framework.prior.schema import validate_trackgroups
from .schema import validate_posterior
from .normal_normal import combine_normal_normal


def forecast_posterior(model_prediction, prior, *, group_columns=(), function=None, **kwargs):
    model_prediction = validate_model_prediction(model_prediction, group_columns)
    prior = validate_trackgroups(prior, group_columns)
    function = function or combine_normal_normal
    result = function(model_prediction, prior, group_columns=group_columns, **kwargs)
    return validate_posterior(result, group_columns)
''',

    # ============================================================
    # PROFILES
    # ============================================================
    "src/wim_framework/profiles/__init__.py": r'''
from .profile import ForecastProfile
from .loader import ProfileLoader

__all__ = ["ForecastProfile", "ProfileLoader"]
''',

    "src/wim_framework/profiles/profile.py": r'''
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from wim_framework.schema import normalize_group_columns, prediction_keys


class ForecastProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    profile_id: str = Field(min_length=1)
    description: str | None = None
    study_year: int | None = Field(default=None, ge=2000)

    # []: alleen de vaste sleutels. Iedere extra kolomnaam is toegestaan.
    group_columns: list[str] = Field(default_factory=list)

    data_loader: str = "studielink"
    data_loader_config: dict[str, Any] = Field(default_factory=dict)
    priors_file: str | None = None

    applications_model: str = "simple_counts"
    applications_config: dict[str, Any] = Field(default_factory=dict)
    conversions_model: str = "beta_binomial"
    conversions_config: dict[str, Any] = Field(default_factory=dict)
    prediction_function: str = "independent_moments"
    prediction_config: dict[str, Any] = Field(default_factory=dict)
    posterior_function: str = "normal_normal"
    posterior_config: dict[str, Any] = Field(default_factory=dict)

    output_format: Literal["polars"] = "polars"
    # Opslag is geen onderdeel van de generieke forecast-pipeline.
    store_to_delta: bool = False
    credible_interval: float = Field(default=0.95, gt=0, lt=1)

    @field_validator("group_columns", mode="before")
    @classmethod
    def validate_group_columns(cls, value):
        return normalize_group_columns(value)

    @property
    def key_columns(self) -> list[str]:
        return prediction_keys(self.group_columns)
''',

    "src/wim_framework/profiles/loader.py": r'''
from pathlib import Path
import yaml
from .profile import ForecastProfile


class ProfileLoader:
    def __init__(self, profiles_dir):
        self.profiles_dir = Path(profiles_dir)

    def load_profile(self, profile_name):
        path = self.profiles_dir / f"{profile_name}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Profile niet gevonden: {path}")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Profile YAML moet een mapping bevatten")
        return ForecastProfile.model_validate(config)
''',

    # ============================================================
    # PUBLIC API / REGISTRIES / PIPELINE
    # ============================================================
    "src/wim_framework/api/registry.py": r'''
"""Registraties voor modelklassen en losse functies.

    register_model/register_function zijn equivalenten voor modelregistraties.
    De application/conversion-pipeline accepteert een modelklasse met forecast()
    of een functie (data, *, group_columns, **config).
    """


class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._entries = {}

    def register(self, name, implementation, *, replace=False):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Registratienaam mag niet leeg zijn")
        if not callable(implementation):
            raise TypeError("Registreer een klasse of callable functie")
        if name in self._entries and not replace:
            raise ValueError(f"{self.kind} '{name}' is al geregistreerd; gebruik replace=True")
        self._entries[name] = implementation

    def get(self, name):
        try:
            return self._entries[name]
        except KeyError as exc:
            raise ValueError(f"{self.kind} '{name}' niet gevonden; beschikbaar: {self.list()}") from exc

    def list(self):
        return list(self._entries)

    def __contains__(self, name):
        return name in self._entries

    register_loader = register
    register_model = register
    register_function = register
    get_loader = get
    get_model = get
    get_function = get
    list_loaders = list
    list_models = list
    list_functions = list


class LoaderRegistry(Registry):
    def __init__(self):
        super().__init__("Loader")


class ApplicationsModelRegistry(Registry):
    def __init__(self):
        super().__init__("Applications model/function")


class ConversionsModelRegistry(Registry):
    def __init__(self):
        super().__init__("Conversions model/function")


loader_registry = LoaderRegistry()
applications_registry = ApplicationsModelRegistry()
conversions_registry = ConversionsModelRegistry()
predictions_registry = Registry("Prediction function")
posterior_registry = Registry("Posterior function")


def _register_defaults():
    from wim_framework.data.loaders import StudielinkLoader, WeeklyCountsLoader
    from wim_framework.applications.model import SimpleApplicationsModel
    from wim_framework.conversions.model import BetaBinomialConversions
    from wim_framework.predictions.combiner import combine_independent_moments
    from wim_framework.posterior.normal_normal import combine_normal_normal

    loader_registry.register_loader("studielink", StudielinkLoader)
    loader_registry.register_loader("weekly_counts", WeeklyCountsLoader)
    applications_registry.register_model("simple_counts", SimpleApplicationsModel)
    conversions_registry.register_model("beta_binomial", BetaBinomialConversions)
    predictions_registry.register_function("independent_moments", combine_independent_moments)
    posterior_registry.register_function("normal_normal", combine_normal_normal)


_register_defaults()
''',

    "src/wim_framework/api/pipeline.py": r'''
from dataclasses import dataclass
from functools import partial
import polars as pl

from wim_framework.profiles import ForecastProfile
from wim_framework.corebestand import validate_wim_corebestand
from wim_framework.prior import load_prior_tables, add_trackgroup_id, validate_trackgroups
from wim_framework.applications.forecast import forecast_applications
from wim_framework.conversions.forecast import forecast_conversions
from wim_framework.predictions.forecast import forecast_predictions
from wim_framework.posterior.forecast import forecast_posterior
from .registry import (
    loader_registry, applications_registry, conversions_registry,
    predictions_registry, posterior_registry,
)


@dataclass(frozen=True)
class ForecastResult:
    applications: pl.DataFrame
    conversion_rates: pl.DataFrame
    model_prediction: pl.DataFrame
    posterior: pl.DataFrame


def _resolve_model(registry, name, config):
    implementation = registry.get(name)
    if isinstance(implementation, type):
        return implementation(**config)
    return partial(implementation, **config)


def forecast_pipeline(core=None, prior=None, profile=None, *, id_mapping=None) -> ForecastResult:
    """WIM core -> applications/rates -> model_prediction -> posterior.

    Geef bij voorkeur core en genormaliseerde prior expliciet mee. Als ze
    ontbreken gebruikt de API respectievelijk de loader en priors_file.
    """
    if profile is None:
        profile = ForecastProfile(profile_id="default")
    elif not isinstance(profile, ForecastProfile):
        profile = ForecastProfile.model_validate(profile)
    groups = profile.group_columns
    if profile.store_to_delta:
        raise NotImplementedError(
            "Delta-opslag hoort in de instellingspipeline; gebruik store_to_delta=False "
            "en schrijf ForecastResult daarna zelf weg"
        )
    if prior is None:
        if profile.priors_file is None:
            raise ValueError("Geef een prior DataFrame of profile.priors_file mee")
        prior, loaded_mapping = load_prior_tables(profile.priors_file, groups)
        if id_mapping is None:
            id_mapping = loaded_mapping
    prior = validate_trackgroups(prior, groups)
    if core is None:
        loader = loader_registry.get_loader(profile.data_loader)()
        core = loader.load(**profile.data_loader_config)
    if not isinstance(core, pl.DataFrame):
        raise TypeError("core moet een Polars DataFrame zijn")
    if "trackgroup_id" not in core.columns and id_mapping is not None:
        core = add_trackgroup_id(core, id_mapping, groups)
    core = validate_wim_corebestand(core, groups)
    if profile.study_year is not None:
        core = core.filter(pl.col("study_year") == profile.study_year)
        prior = prior.filter(pl.col("study_year") == profile.study_year)

    application_model = _resolve_model(
        applications_registry, profile.applications_model, profile.applications_config,
    )
    conversion_model = _resolve_model(
        conversions_registry, profile.conversions_model, profile.conversions_config,
    )
    applications = forecast_applications(application_model, core, group_columns=groups)
    rates = forecast_conversions(conversion_model, core, group_columns=groups)
    prediction = forecast_predictions(
        applications, rates, group_columns=groups,
        function=predictions_registry.get_function(profile.prediction_function),
        **profile.prediction_config,
    )
    posterior = forecast_posterior(
        prediction, prior, group_columns=groups,
        function=posterior_registry.get_function(profile.posterior_function),
        **profile.posterior_config,
    )
    return ForecastResult(applications, rates, prediction, posterior)
''',

    "src/wim_framework/api/validators.py": r'''
from wim_framework.profiles import ForecastProfile
from wim_framework.corebestand import validate_corebestand
from .registry import loader_registry, applications_registry, conversions_registry


def validate_profile(profile):
    try:
        ForecastProfile.model_validate(profile)
        return True
    except (ValueError, TypeError):
        return False


def validate_loader_config(loader_name, config):
    """Controleer registratie en configuratievorm; constructor valideert details."""
    return isinstance(config, dict) and isinstance(loader_name, str) and loader_name in loader_registry


def validate_model_config(model_name, config):
    return (isinstance(config, dict) and isinstance(model_name, str)
            and (model_name in applications_registry or model_name in conversions_registry))


def validate_corebestand_data(df, group_columns=()):
    """Retourneer een gevalideerd DataFrame; raise bij contractfouten."""
    return validate_corebestand(df, group_columns)
''',

    "src/wim_framework/api/__init__.py": r'''
from .registry import (
    loader_registry, applications_registry, conversions_registry,
    predictions_registry, posterior_registry,
)
from .pipeline import ForecastResult, forecast_pipeline
from wim_framework.applications import forecast_applications, validate_applications
from wim_framework.conversions import forecast_conversions, validate_conversion_rates
from wim_framework.predictions import forecast_predictions, validate_model_prediction
from wim_framework.posterior import forecast_posterior, validate_posterior

__all__ = [
    "loader_registry", "applications_registry", "conversions_registry",
    "predictions_registry", "posterior_registry", "ForecastResult", "forecast_pipeline",
    "forecast_applications", "forecast_conversions", "forecast_predictions", "forecast_posterior",
    "validate_applications", "validate_conversion_rates", "validate_model_prediction", "validate_posterior",
]
''',

    # ============================================================
    # EXAMPLE PROFILE AND DOCUMENTATION
    # ============================================================
    "profiles/example.yaml": r'''
profile_id: example
study_year: 2026

# Geen extra dimensies: []
# Alleen herkomst: [origin]
# Herkomst + een universiteitsspecifieke kolom: [origin, studenttype]
group_columns: []

# Optioneel; niet nodig als core en prior expliciet worden meegegeven.
# priors_file: priors/prior_2026.xlsx
data_loader: studielink
data_loader_config:
  path: data/corebestand.parquet

applications_model: simple_counts
applications_config:
  statuses: [enrolled, requested, withdrawn]
  variance_scale: 1.0

conversions_model: beta_binomial
conversions_config:
  alpha: 1.0
  beta: 1.0
  denominator_statuses: [enrolled, requested, withdrawn]

prediction_function: independent_moments
prediction_config: {}
posterior_function: normal_normal
posterior_config: {}

output_format: polars
store_to_delta: false
credible_interval: 0.95
''',

    "README_WIM.md": r'''
# WIM framework

## Installatie

Python 3.10 of nieuwer:

```bash
python create_files.py
python -m pip install -e ".[dev]"
python -m pytest
```

De generator overschrijft frameworkbestanden. Een bestaande `pyproject.toml`
wordt behouden; voeg dan zelf de afhankelijkheden toe:
`polars>=1.0`, `pydantic>=2.0`, `PyYAML>=6.0`, `fastexcel>=0.12`,
en voor tests `pytest>=8.0`. Gebruik de `src` package-layout.

## Contracten

Vaste voorspelsleutel:
`study_year, program_id, trackgroup_id, fixus, vcode`.

Extra dimensies worden uitsluitend bepaald door `ForecastProfile.group_columns`.
Voorbeelden: `[]`, `["origin"]`, `["studenttype"]`,
`["origin", "studenttype"]`, of andere aangeleverde kolomnamen.
Een studenttype-kolom is nergens in de implementatie hardcoded.

| Tabel | Extra verplichte kolommen |
| --- | --- |
| WIM corebestand | `status`, `count` |
| Applications | `application_count`, `application_var` |
| Conversion rates | `p_estimated`, `p_var` |
| Model prediction | `model_prediction_mean`, `model_prediction_var` |
| Posterior | `posterior_mean`, `posterior_var` |

`status` is `enrolled`, `requested` of `withdrawn`.
`vcode` is een WIM-telweek van 1 tot en met 55, niet een ISO-weeknummer.
Alle variantiekolommen zijn **varianties**, geen standaarddeviaties.
Outputgemiddelden en varianties hebben datatype Float64.

`institution_id`, `type_he` en `origin` zijn optionele standaardkolommen in
het corebestand. Als je meerdere instellingen samen aanlevert, voeg dan
`institution_id` toe aan `group_columns` om vermenging te voorkomen.
Nullwaarden in sleutels, actieve dimensies en verplichte meetkolommen zijn
niet toegestaan. Extra kolommen blijven toegestaan.

De standaard application- en conversiemodellen leveren alleen waargenomen
weken op. De standaard posteriorfunctie maakt **alle 55 weken per priorgroep**:
ontbreekt een modelvoorspelling, dan blijven `posterior_mean` en `posterior_var`
gelijk aan de prior. `prediction_available` maakt dit zichtbaar. Er worden
geen fictieve coretellingen of toekomstprognoses aangemaakt.

## Gebruik

```python
import polars as pl
from wim_framework.api import forecast_pipeline
from wim_framework.profiles import ForecastProfile
from wim_framework.prior import load_prior_tables, add_trackgroup_id

profile = ForecastProfile(
    profile_id="faculty",
    study_year=2026,
    group_columns=["origin"],
)

# Deze prior moet óók een origin-kolom hebben: één prior per groep/herkomst.
prior, mapping = load_prior_tables("priors/prior_2026.xlsx", profile.group_columns)
core = pl.read_parquet("data/corebestand.parquet")
if "trackgroup_id" not in core.columns:
    core = add_trackgroup_id(core, mapping, profile.group_columns)

result = forecast_pipeline(core=core, prior=prior, profile=profile)
print(result.applications)
print(result.conversion_rates)
print(result.model_prediction)
print(result.posterior)
```

## Priors en alias-ID's

Een ruwe prior heeft minimaal:
`study_year, program_id, fixus, track_id_type, track_id, prior_mean, prior_var`,
aangevuld met de geconfigureerde groepsdimensies.
Metadata zoals `faculty`, `program`, `track` en `type_he` mag worden meegeleverd.

`track_id="123;456"` koppelt beide aliases aan canonieke `trackgroup_id="123"`.
`track_id_type` is de naam van de corekolom met het alias-ID.
Zonder aparte tracks kan dat `program_id` zijn met `track_id=str(program_id)`.

`prior_to_track_tables` levert:
- `trackgroups`: genormaliseerde priors, inclusief extra dimensies en metadata;
- `id_mapping`: aliases voor koppeling op `program_id`, `fixus` en het alias-ID.

De mapping geldt over studiejaren heen. Een alias kan niet ongemerkt van
canonieke trackgroep veranderen. Niet-gematchte coretellingen vallen bij
`add_trackgroup_id` af, overeenkomstig het prior-universum.

De posteriorfunctie accepteert de **genormaliseerde** prior, zonder `vcode`.
Bij extra dimensies moet de prior hetzelfde groepsniveau hebben. Een prior
op alleen trackniveau wordt niet automatisch gekopieerd naar herkomst- of
studenttypesubgroepen. Aggregeer eerst de modeluitvoer naar trackniveau of
lever passende subgroeppriors aan; aggregatie van varianties vereist eigen
keuzes over onderlinge afhankelijkheid.

## Eenvoudige defaults en aannames

- `simple_counts`: som van aanvragen per groep/week; standaard tellen alle
  drie statussen mee. Variantiebaseline: telling maal `variance_scale`.
  Dit model extrapoleert nog geen toekomstige instroom.
- `beta_binomial`: Beta-gecorrigeerd aandeel `enrolled` in de gekozen
  statuspopulatie. `p_var` betreft onzekerheid over de kans, niet `p*(1-p)`
  als Bernoulli-variantie. Nog openstaande aanvragen zijn geen definitieve
  mislukkingen: deze simpele statusbaseline vervangt geen eindconversiemodel.
- `independent_moments`: exacte momenten van `A*P` **als A en P onafhankelijk
  zijn**. Dit is onzekerheid over verwachte inschrijvingen, zonder aanvullende
  binomiale uitkomstrandomness. Gebruik een custom functie voor gezamenlijke
  draws, covariantie of een posterior predictive count-verdeling.
- `normal_normal`: precisiegewogen Normal-Normal update. De modeluitvoer wordt
  daarbij als benaderde likelihood behandeld. Dit is niet geldig als dezelfde
  prior al in de modeluitvoer zit. Geen sequentiële dubbelweging tussen weken.
  Een modelvariantie van nul resulteert in die deterministische modeluitkomst.
- `credible_interval` is gereserveerd voor eigen uitvoerfuncties: deze defaults
  leveren alleen gemiddelde en variantie, geen intervalkolommen.
- Delta-opslag is instellingsspecifiek en wordt niet door deze pipeline gedaan.

## Eigen functies via de API

Registratie van losse functies:

```python
from wim_framework.api import (
    applications_registry, conversions_registry,
    predictions_registry, posterior_registry,
)

# eigen_applications(core, *, group_columns, **config) -> ApplicationsSchema
applications_registry.register_function("my_applications", eigen_applications)

# eigen_rates(core, *, group_columns, **config) -> ConversionRateSchema
conversions_registry.register_function("my_rates", eigen_rates)

# eigen_prediction(applications, rates, *, group_columns, **config)
# -> ModelPredictionSchema
predictions_registry.register_function("my_prediction", eigen_prediction)

# eigen_posterior(model_prediction, prior, *, group_columns, **config)
# -> PosteriorSchema
posterior_registry.register_function("my_posterior", eigen_posterior)
```

Dit zijn registratiesyntaxvoorbeelden; de vier eigen functies moeten eerst
zelf worden gedefinieerd. Kies vervolgens de registratienamen in het profiel.
Application- en conversieregistraties accepteren ook modelklassen: de
constructor ontvangt de bijbehorende config, en `forecast` ontvangt het
corebestand en `group_columns`. Alle inputs en outputs worden door de API
gevalideerd. Een custom posterior bepaalt zelf of alle 55 weken nodig zijn;
het generieke schema valideert het bereik en de unieke sleutel, niet volledigheid.

`HierarchicalBayesianApplications` en `HierarchicalBinomialConversions` zijn
alleen expliciete compatibiliteitsstubs, niet standaard geregistreerd en niet
bedoeld als werkende Bayesiaanse modellen.
''',

    # ============================================================
    # TESTS
    # ============================================================
    "tests/test_wim_framework.py": r'''
import pytest
import polars as pl

from wim_framework.api import forecast_pipeline, applications_registry
from wim_framework.profiles import ForecastProfile
from wim_framework.corebestand import validate_wim_corebestand
from wim_framework.prior import prior_to_track_tables, add_trackgroup_id
from wim_framework.predictions import combine_independent_moments
from wim_framework.conversions import validate_conversion_rates


def make_core():
    return pl.DataFrame({
        "study_year": [2026, 2026, 2026],
        "program_id": [100, 100, 100],
        "trackgroup_id": ["t1", "t1", "t1"],
        "fixus": [False, False, False],
        "vcode": [10, 10, 10],
        "status": ["enrolled", "requested", "withdrawn"],
        "count": [60, 30, 10],
        "origin": ["NL", "NL", "NL"],
        "custom_category": ["new", "new", "new"],
    })


def make_prior():
    return pl.DataFrame({
        "study_year": [2026], "program_id": [100], "trackgroup_id": ["t1"],
        "fixus": [False], "prior_mean": [70.0], "prior_var": [25.0],
        "origin": ["NL"], "custom_category": ["new"],
    })


@pytest.mark.parametrize("groups", [[], ["origin"], ["custom_category"], ["origin", "custom_category"]])
def test_pipeline_and_week_grid(groups):
    result = forecast_pipeline(make_core(), make_prior(), ForecastProfile(profile_id="test", group_columns=groups))
    assert result.applications.height == 1
    assert result.applications["application_count"][0] == 100.0
    assert result.applications["application_var"][0] == 100.0
    assert result.conversion_rates["p_estimated"][0] == pytest.approx(61 / 102)
    assert result.posterior.height == 55
    assert result.posterior["vcode"].to_list() == list(range(1, 56))
    assert result.posterior["prediction_available"].sum() == 1
    absent = result.posterior.filter(pl.col("vcode") == 11)
    assert absent["posterior_mean"][0] == 70.0
    assert absent["posterior_var"][0] == 25.0
    observed = result.posterior.filter(pl.col("vcode") == 10)
    mu_m = result.model_prediction["model_prediction_mean"][0]
    var_m = result.model_prediction["model_prediction_var"][0]
    assert observed["posterior_mean"][0] == pytest.approx((25 * mu_m + var_m * 70) / (25 + var_m))
    assert observed["posterior_var"][0] == pytest.approx(25 * var_m / (25 + var_m))


def test_independent_product_variance():
    keys = make_core().select("study_year", "program_id", "trackgroup_id", "fixus", "vcode").unique()
    apps = keys.with_columns(pl.lit(100.0).alias("application_count"), pl.lit(9.0).alias("application_var"))
    rates = keys.with_columns(pl.lit(0.5).alias("p_estimated"), pl.lit(0.01).alias("p_var"))
    prediction = combine_independent_moments(apps, rates)
    assert prediction["model_prediction_mean"][0] == 50.0
    assert prediction["model_prediction_var"][0] == pytest.approx(9 * .01 + 9 * .5**2 + .01 * 100**2)
    with pytest.raises(ValueError, match="sleutels sluiten niet aan"):
        combine_independent_moments(apps, rates.with_columns(pl.lit(11).alias("vcode")))


@pytest.mark.parametrize("column,value", [
    ("vcode", 0), ("vcode", 56), ("vcode", 1.5),
    ("count", -1), ("status", "unknown"), ("count", None),
])
def test_invalid_core(column, value):
    with pytest.raises(ValueError):
        validate_wim_corebestand(make_core().with_columns(pl.lit(value).alias(column)))


def test_missing_custom_dimension():
    profile = ForecastProfile(profile_id="test", group_columns=["missing_column"])
    with pytest.raises(ValueError, match="missing_column"):
        forecast_pipeline(make_core(), make_prior(), profile)


def test_dimensioned_prior_required():
    with pytest.raises(ValueError, match="origin"):
        forecast_pipeline(make_core(), make_prior().drop("origin"),
                          ForecastProfile(profile_id="test", group_columns=["origin"]))


def test_alias_mapping_preserves_custom_dimensions():
    raw = make_prior().drop("trackgroup_id").with_columns(
        pl.lit("source_track").alias("track_id_type"), pl.lit("t1;t2").alias("track_id"),
    )
    prior, mapping = prior_to_track_tables(raw, ["origin", "custom_category"])
    assert "custom_category" in prior.columns
    assert mapping.height == 2
    core = make_core().drop("trackgroup_id").with_columns(pl.lit("t2").alias("source_track"))
    result = add_trackgroup_id(core, mapping, ["origin", "custom_category"])
    assert result["trackgroup_id"].to_list() == ["t1", "t1", "t1"]
    assert result["count"].sum() == 100


def test_reject_non_finite_probability_variance():
    keys = make_core().select("study_year", "program_id", "trackgroup_id", "fixus", "vcode").unique()
    for variance in (float("nan"), float("inf"), -0.1, 0.3):
        rates = keys.with_columns(pl.lit(0.5).alias("p_estimated"), pl.lit(variance).alias("p_var"))
        with pytest.raises(ValueError):
            validate_conversion_rates(rates)


def test_empty_core_uses_prior_for_all_weeks():
    result = forecast_pipeline(make_core().head(0), make_prior())
    assert result.applications.is_empty()
    assert result.model_prediction.is_empty()
    assert result.posterior.height == 55
    assert not result.posterior["prediction_available"].any()


def test_custom_function_registration():
    def custom(core, *, group_columns=(), variance=0.0):
        keys = ["study_year", "program_id", "trackgroup_id", "fixus", *group_columns, "vcode"]
        return core.select(keys).unique().with_columns(
            pl.lit(10.0).alias("application_count"), pl.lit(variance).alias("application_var"),
        )
    applications_registry.register_function("test_custom", custom, replace=True)
    profile = ForecastProfile(profile_id="test", applications_model="test_custom",
                              applications_config={"variance": 2.0})
    result = forecast_pipeline(make_core(), make_prior(), profile)
    assert result.applications["application_count"][0] == 10.0
    assert result.applications["application_var"][0] == 2.0
''',
}


# Beide trainerbestanden hebben hetzelfde generieke fit-contract.
for package, class_name in (
    ("applications", "ApplicationsModelTrainer"),
    ("conversions", "ConversionsModelTrainer"),
):
    files[f"src/wim_framework/{package}/training.py"] = f'''
from wim_framework.corebestand import validate_wim_corebestand


class {class_name}:
    def __init__(self, model):
        self.model = model

    def train(self, data, *, group_columns=(), **kwargs):
        data = validate_wim_corebestand(data, group_columns)
        if not callable(getattr(self.model, "fit", None)):
            raise NotImplementedError("Dit model implementeert geen fit()")
        return self.model.fit(data, group_columns=group_columns, **kwargs)
'''


# Alleen aangemaakt wanneer er nog geen projectconfiguratie bestaat.
project_files = {
    "pyproject.toml": r'''
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "wim-framework"
version = "0.2.0"
description = "Configurable student application, conversion and enrollment forecasts"
requires-python = ">=3.12"
dependencies = [
    "polars>=1.0",
    "pydantic>=2.0",
    "PyYAML>=6.0",
    "fastexcel>=0.12",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
''',
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create/update the WIM framework files")
    parser.add_argument("--root", type=Path, default=Path("."), help="Project directory")
    parser.add_argument("--no-overwrite", action="store_true", help="Keep all existing files")
    args = parser.parse_args()

    for relative_path, content in files.items():
        create_file(args.root / relative_path, content, overwrite=not args.no_overwrite)
    for relative_path, content in project_files.items():
        create_file(args.root / relative_path, content, overwrite=False)

    print("\nFramework structure created successfully!")
    print("Next: python -m pip install -e \".[dev]\"")
    print("Then: python -m pytest")
    print("See README_WIM.md for contracts, assumptions and API examples.")


if __name__ == "__main__":
    main()
