from pathlib import Path

def create_file(path, content):
    """Create a file with content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")

    print(f"✓ Created: {path}")


files = {

# ============================================================
# CORE
# ============================================================

"src/wim_framework/__init__.py": '''
__version__ = "0.1.0"
''',

# ============================================================
# API
# ============================================================

"src/wim_framework/api/__init__.py": '''
from .registry import (
    loader_registry,
    applications_registry,
    conversions_registry,
)

__all__ = [
    "loader_registry",
    "applications_registry",
    "conversions_registry",
]
''',

"src/wim_framework/api/registry.py": '''
class LoaderRegistry:
    """Registry for custom data loaders."""

    def __init__(self):
        self._loaders = {}

    def register_loader(self, name, loader_class):
        self._loaders[name] = loader_class

    def get_loader(self, name):
        if name not in self._loaders:
            raise ValueError(f"Loader '{name}' not found")
        return self._loaders[name]

    def list_loaders(self):
        return list(self._loaders.keys())


class ApplicationsModelRegistry:
    """Registry for applications prediction models."""

    def __init__(self):
        self._models = {}

    def register_model(self, name, model_class):
        self._models[name] = model_class

    def get_model(self, name):
        if name not in self._models:
            raise ValueError(f"Applications model '{name}' not found")
        return self._models[name]

    def list_models(self):
        return list(self._models.keys())


class ConversionsModelRegistry:
    """Registry for conversions prediction models."""

    def __init__(self):
        self._models = {}

    def register_model(self, name, model_class):
        self._models[name] = model_class

    def get_model(self, name):
        if name not in self._models:
            raise ValueError(f"Conversions model '{name}' not found")
        return self._models[name]

    def list_models(self):
        return list(self._models.keys())


# Global registries
loader_registry = LoaderRegistry()
applications_registry = ApplicationsModelRegistry()
conversions_registry = ConversionsModelRegistry()
''',

"src/wim_framework/api/validators.py": '''
from wim_framework.profiles.profile import ForecastProfile
from wim_framework.corebestand.schema import validate_corebestand


def validate_profile(profile):
    """Validate profile object."""
    try:
        if isinstance(profile, ForecastProfile):
            return True

        ForecastProfile.model_validate(profile)
        return True

    except Exception:
        return False


def validate_loader_config(loader_name, config):
    """Validate loader configuration."""
    if not isinstance(config, dict):
        return False

    return loader_name in ("studielink", "weekly_counts")


def validate_model_config(model_name, config):
    """Validate model configuration."""
    if not isinstance(config, dict):
        return False

    return isinstance(model_name, str) and bool(model_name)


def validate_corebestand_data(df):
    """Validate corebestand DataFrame."""
    return validate_corebestand(df)
''',

# ============================================================
# COREBESTAND
# ============================================================

"src/wim_framework/corebestand/__init__.py": '''
from .schema import CorebestandSchema, WIMCorebestandSchema,validate_wim_corebestand, validate_corebestand
from .loader import add_trackgroup_id

__all__ = [
    "CorebestandSchema",
    "WIMCorebestandSchema",
    "validate_corebestand",
    "validate_wim_corebestand",
    "add_trackgroup_id",
]
''',

"src/wim_framework/corebestand/schema.py": '''
"""Contract voor het corebestand.

Het corebestand is voor elke instelling hetzelfde. Instellingen leveren een
Polars DataFrame aan dat door `validate_corebestand` moet komen. Extra
(instellingsspecifieke) kolommen zijn toegestaan.
"""

import polars as pl


class CorebestandSchema:
    """Verplichte kolommen van het corebestand, een rij per telling."""

    REQUIRED_COLUMNS = {
        "vcode": {"dtype": pl.Int64, "constraints": "ge 1, le 55"},
        "study_year": {"dtype": pl.Int64, "constraints": "ge 2000"},
        "institution_id": {"dtype": pl.Utf8},
        "type_he": {"dtype": pl.Utf8, "constraints": "in ['B', 'M']"},
        "program_id": {"dtype": pl.Int64},
        "fixus": {"dtype": pl.Boolean},
        "origin": {"dtype": pl.Utf8, "constraints": "in ['EEA', 'nonEEA', 'NL']"},
        "count": {"dtype": pl.Int64, "constraints": "ge 0"},
    }

    DESCRIPTIONS = {
        "vcode": "Weeknummer. 1 = eerste week, 53 = 1 oktober, 55 = half/eind oktober.",
        "study_year": "Studiejaar, bijvoorbeeld 2026 (2026/27).",
        "institution_id": "ID van de instelling.",
        "type_he": "Bachelor (B) of master (M).",
        "program_id": "Programma-ID (isatcode).",
        "fixus": "Numerus fixus.",
        "origin": "Herkomst van de student.",
        "count": "Aantal studenten.",
    }

    @classmethod
    def validate(cls, df: pl.DataFrame) -> pl.DataFrame:
        """Valideer een DataFrame tegen het corebestand-contract.

        Args:
            df: DataFrame van de instelling.

        Returns:
            Het gevalideerde (en waar nodig gecaste) DataFrame.

        Raises:
            ValueError: Als verplichte kolommen ontbreken of waarden ongeldig zijn.
        """
        missing = set(cls.REQUIRED_COLUMNS.keys()) - set(df.columns)
        if missing:
            raise ValueError(f"Verplichte kolommen ontbreken: {sorted(missing)}")

        # Validate data types and constraints
        for col, spec in cls.REQUIRED_COLUMNS.items():
            df = df.with_columns(pl.col(col).cast(spec["dtype"]))

            if col == "vcode":
                invalid = df.filter((pl.col(col) < 1) | (pl.col(col) > 55))
                if invalid.height > 0:
                    raise ValueError(f"vcode moet tussen 1 en 55 zijn")

            if col == "study_year":
                invalid = df.filter(pl.col(col) < 2000)
                if invalid.height > 0:
                    raise ValueError(f"study_year moet >= 2000 zijn")

            if col == "type_he":
                invalid = df.filter(~pl.col(col).is_in(["B", "M"]))
                if invalid.height > 0:
                    raise ValueError(f"type_he moet 'B' of 'M' zijn")

            if col == "origin":
                invalid = df.filter(~pl.col(col).is_in(["EEA", "nonEEA", "NL"]))
                if invalid.height > 0:
                    raise ValueError(f"origin moet 'EEA', 'nonEEA' of 'NL' zijn")

            if col == "count":
                invalid = df.filter(pl.col(col) < 0)
                if invalid.height > 0:
                    raise ValueError(f"count mag niet negatief zijn")

        return df


class WIMCorebestandSchema(CorebestandSchema):
    """Corebestand met `trackgroup_id`.

    Hierarchie: `program_id` > `trackgroup_id` > track-ID. Alleen rijen die in
    het prior-bestand voorkomen zijn aanwezig.
    """

    REQUIRED_COLUMNS = {
        **CorebestandSchema.REQUIRED_COLUMNS,
        "trackgroup_id": {"dtype": pl.Utf8},
    }

    DESCRIPTIONS = {
        **CorebestandSchema.DESCRIPTIONS,
        "trackgroup_id": "Canonieke track-ID uit het prior-bestand.",
    }


def validate_corebestand(df: pl.DataFrame) -> pl.DataFrame:
    """Valideer een DataFrame tegen het corebestand-contract.

    Args:
        df: DataFrame van de instelling.

    Returns:
        Het gevalideerde (en waar nodig gecaste) DataFrame.

    Raises:
        ValueError: Bevat alle overtredingen.
    """
    return CorebestandSchema.validate(df)


def validate_wim_corebestand(df: pl.DataFrame) -> pl.DataFrame:
    """Valideer een DataFrame tegen het WIM corebestand-contract."""
    return WIMCorebestandSchema.validate(df)
''',

"src/wim_framework/corebestand/loader.py": '''
"""Koppelt het corebestand aan de tracks uit het prior-bestand."""

import polars as pl

from wim_framework.corebestand.schema import validate_corebestand, WIMCorebestandSchema


def add_trackgroup_id(core: pl.DataFrame, tracks: pl.DataFrame) -> pl.DataFrame:
    """Voeg `trackgroup_id` toe aan het corebestand.

    Per `track_id_type` in `tracks` wordt de kolom met die naam in `core`
    gebruikt als track-ID. Gekoppeld wordt op `program_id` en dat track-ID.
    Een opleiding zonder tracks heeft `track_id_type == "program_id"` en
    `track_id == str(program_id)`. De koppeling werkt over alle studiejaren,
    zodat historische rijen dezelfde `trackgroup_id` krijgen.

    Rijen in `core` zonder match in `tracks` vallen af, want het prior-bestand
    bepaalt waarvoor voorspeld wordt.

    Args:
        core: Corebestand van de instelling (wordt eerst gevalideerd).
        tracks: Resultaat van `wim_framework.track.load_tracks`.

    Returns:
        Gevalideerd DataFrame met alle kolommen van `core` plus `trackgroup_id`.

    Raises:
        ValueError: Als een `track_id_type` geen kolom in `core` is, als een
            opleiding meerdere `track_id_type`'s heeft, of als een track-ID aan
            meerdere groepen is gekoppeld.
    """
    core = validate_corebestand(core)
    mapping = tracks.select("program_id", "track_id_type", "track_id", "trackgroup_id").unique()
    types = mapping["track_id_type"].unique().to_list()

    if missing := set(types) - set(core.columns):
        raise ValueError(f"track_id_type verwijst naar kolommen die niet in het corebestand staan: {sorted(missing)}")

    duplicates = mapping.group_by("program_id").agg(pl.col("track_id_type").n_unique().alias("n")).filter(pl.col("n") > 1)
    if duplicates.height > 0:
        raise ValueError("Een program_id mag maar één track_id_type hebben.")

    if mapping.select("program_id", "track_id").is_duplicated().any():
        raise ValueError("Een (program_id, track_id) hoort bij meerdere trackgroup_id's.")

    parts = []
    for t in types:
        track_mapping = mapping.filter(pl.col("track_id_type") == t).select(
            "program_id", "trackgroup_id", _key="track_id"
        )
        part = (
            core.with_columns(pl.col(t).cast(pl.Utf8).alias("_key"))
            .join(
                track_mapping.with_columns(pl.col("_key").cast(pl.Utf8)),
                on=["program_id", "_key"],
                how="inner",
            )
            .drop("_key")
        )
        parts.append(part)

    result = pl.concat(parts)
    return WIMCorebestandSchema.validate(result)
''',

# ============================================================
# TRACKS (PRIORS)
# ============================================================

"src/wim_framework/tracks/__init__.py": '''
from .schema import (
    PriorTabel,
    TrackGroups,
    validate_prior,
    validate_trackgroups,
)
from .loader import prior_to_track_tables, load_prior_tables

__all__ = [
    "PriorTabel",
    "TrackGroups",
    "validate_prior",
    "validate_trackgroups",
    "prior_to_track_tables",
    "load_prior_tables",
]
''',

"src/wim_framework/tracks/schema.py": '''
"""Tracks en opleidingen zoals gedefinieerd in het prior-bestand.

Het prior-bestand bepaalt voor welke tracks voorspellingen worden gemaakt.
Tracks worden weergegeven als Polars DataFrame met één rij per track-ID.
"""

import polars as pl
import re


class PriorTabel:
    """Verplichte kolommen van prior-bestand (bijv. prior_2026.xlsx).
    
    Extra kolommen zijn toegestaan.
    """

    REQUIRED_COLUMNS = {
        "study_year": {"dtype": pl.Int64, "constraints": "ge 2000"},
        "type_he": {"dtype": pl.Utf8, "constraints": "in ['B', 'M']"},
        "faculty": {"dtype": pl.Utf8},
        "program_id": {"dtype": pl.Int64},
        "program": {"dtype": pl.Utf8},
        "track_id_type": {"dtype": pl.Utf8},
        "track_id": {"dtype": pl.Utf8},
        "track": {"dtype": pl.Utf8},
        "fixus": {"dtype": pl.Boolean},
        "prior_mean": {"dtype": pl.Float64, "constraints": "ge 0"},
        "prior_var": {"dtype": pl.Float64, "constraints": "gt 0"},
    }

    @classmethod
    def validate(cls, df: pl.DataFrame) -> pl.DataFrame:
        """Valideer een DataFrame tegen het prior-contract.

        Args:
            df: Prior DataFrame.

        Returns:
            Het gevalideerde (en waar nodig gecaste) DataFrame.

        Raises:
            ValueError: Als verplichte kolommen ontbreken of waarden ongeldig zijn.
        """
        missing = set(cls.REQUIRED_COLUMNS.keys()) - set(df.columns)
        if missing:
            raise ValueError(f"Verplichte kolommen ontbreken in prior: {sorted(missing)}")

        # Cast data types
        for col, spec in cls.REQUIRED_COLUMNS.items():
            df = df.with_columns(pl.col(col).cast(spec["dtype"]))

        # Validate constraints
        if df.filter(pl.col("study_year") < 2000).height > 0:
            raise ValueError("study_year moet >= 2000 zijn")

        if df.filter(~pl.col("type_he").is_in(["B", "M"])).height > 0:
            raise ValueError("type_he moet 'B' of 'M' zijn")

        if df.filter(pl.col("prior_mean") < 0).height > 0:
            raise ValueError("prior_mean mag niet negatief zijn")

        if df.filter(pl.col("prior_var") <= 0).height > 0:
            raise ValueError("prior_var moet positief zijn")

        # Validate track_id format: moet separaten met `;` zonder spaties
        invalid_track_ids = df.filter(
            ~pl.col("track_id").str.contains(r"^[^;]+(;[^;]+)*$")
        )
        if invalid_track_ids.height > 0:
            raise ValueError(
                "track_id moet één of meer ID's bevatten gescheiden door `;` (geen spaties)"
            )

        # Check uniqueness - use len() instead of count()
        duplicates = (
            df.group_by("study_year", "program_id", "track_id", "fixus")
            .len()
            .filter(pl.col("len") > 1)
        )

        if duplicates.height > 0:
            print(duplicates)
            raise ValueError(
                "Combinatie (study_year, program_id, track_id, fixus) moet uniek zijn"
            )

        return df


class TrackGroups:
    """Trackgroepentabel: één rij per priorregel, zonder alias-ID-kolommen.
    
    Dit is de genormaliseerde versie van PriorTabel met canonieke track IDs.
    """

    REQUIRED_COLUMNS = {
        "study_year": {"dtype": pl.Int64, "constraints": "ge 2000"},
        "type_he": {"dtype": pl.Utf8, "constraints": "in ['B', 'M']"},
        "faculty": {"dtype": pl.Utf8},
        "program_id": {"dtype": pl.Int64},
        "program": {"dtype": pl.Utf8},
        "track": {"dtype": pl.Utf8},
        "trackgroup_id": {"dtype": pl.Utf8},
        "fixus": {"dtype": pl.Boolean},
        "prior_mean": {"dtype": pl.Float64, "constraints": "ge 0"},
        "prior_var": {"dtype": pl.Float64, "constraints": "gt 0"},
    }

    @classmethod
    def validate(cls, df: pl.DataFrame) -> pl.DataFrame:
        """Valideer een TrackGroups DataFrame."""
        missing = set(cls.REQUIRED_COLUMNS.keys()) - set(df.columns)
        if missing:
            raise ValueError(f"Verplichte kolommen ontbreken in trackgroups: {sorted(missing)}")

        # Cast data types
        for col, spec in cls.REQUIRED_COLUMNS.items():
            df = df.with_columns(pl.col(col).cast(spec["dtype"]))

        # Validate constraints
        if df.filter(pl.col("study_year") < 2000).height > 0:
            raise ValueError("study_year moet >= 2000 zijn")

        if df.filter(~pl.col("type_he").is_in(["B", "M"])).height > 0:
            raise ValueError("type_he moet 'B' of 'M' zijn")

        return df


def validate_prior(df: pl.DataFrame) -> pl.DataFrame:
    """Valideer prior DataFrame."""
    return PriorTabel.validate(df)


def validate_trackgroups(df: pl.DataFrame) -> pl.DataFrame:
    """Valideer trackgroups DataFrame."""
    return TrackGroups.validate(df)
''',

"src/wim_framework/tracks/loader.py": '''
"""Load en process prior-bestanden (Excel of CSV)."""

from pathlib import Path
import polars as pl

from wim_framework.tracks.schema import (
    PriorTabel,
    TrackGroups,
    validate_prior,
    validate_trackgroups,
)


def prior_to_track_tables(
    prior: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Valideer prior-data en maak een trackgroepentabel en ID-mapping.

    Per rij in de prior, worden multiple track-ID's (gescheiden door `;`)
    afgesplitst. De eerste ID wordt de canonieke trackgroup_id.

    Args:
        prior: Prior DataFrame.

    Returns:
        Een tuple van:
        - trackgroups: één rij per priorregel, zonder track_id_type/alias kolommen.
        - id_mapping: één rij per alias-ID, voor koppeling met het corebestand.

    Raises:
        ValueError: Als validatie mislukt.
    """
    prior = validate_prior(prior)

    # Split track_id's op `;` en strip whitespace
    normalized = (
        prior.with_columns(
            _track_ids=(
                pl.col("track_id")
                .str.split(";")
                .list.eval(pl.element().str.strip_chars())
            )
        )
        # Eerste ID wordt canonieke trackgroup_id
        .with_columns(trackgroup_id=pl.col("_track_ids").list.first())
    )

    # Maak trackgroups tabel
    trackgroups = validate_trackgroups(
        normalized.select(
            "study_year",
            "type_he",
            "faculty",
            "program_id",
            "program",
            "track",
            "trackgroup_id",
            "fixus",
            "prior_mean",
            "prior_var",
        )
    )

    # Maak ID-mapping: explode alle track-ID's
    id_mapping = (
        normalized
        .explode("_track_ids")
        .select(
            "program_id",
            "track_id_type",
            pl.col("_track_ids").alias("track_id"),
            "trackgroup_id",
        )
        .unique()
    )

    return trackgroups, id_mapping


def load_prior_tables(
    path: str | Path,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Lees het prior-bestand (Excel of CSV) en maak beide tabellen.

    Args:
        path: Pad naar prior-bestand (.xlsx of .csv).

    Returns:
        Tuple van (trackgroups, id_mapping) DataFrames.

    Raises:
        FileNotFoundError: Als bestand niet bestaat.
        ValueError: Als validatie mislukt.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Prior-bestand niet gevonden: {path}")

    if path.suffix == ".xlsx":
        df = pl.read_excel(path)
    elif path.suffix == ".csv":
        df = pl.read_csv(path)
    else:
        raise ValueError(f"Ongesteund bestandsformaat: {path.suffix}")

    return prior_to_track_tables(df)
''',

# ============================================================
# DATA
# ============================================================

"src/wim_framework/data/__init__.py": '''
from .loaders import BaseLoader, StudielinkLoader, WeeklyCountsLoader

__all__ = [
    "BaseLoader",
    "StudielinkLoader",
    "WeeklyCountsLoader",
]
''',

"src/wim_framework/data/schemas.py": '''
from pydantic import BaseModel, Field
from typing import Optional, Any


class ApplicationData(BaseModel):
    """Schema for application data."""

    week: Optional[str] = None
    applications: Optional[int] = None

    class Config:
        extra = "allow"


class ConversionData(BaseModel):
    """Schema for conversion data."""

    applications: Optional[int] = None
    enrollments: Optional[int] = None
    conversion_rate: Optional[float] = None

    class Config:
        extra = "allow"


class PredictionResult(BaseModel):
    """Schema for prediction results."""

    applications: Optional[float] = None
    conversions: Optional[float] = None
    enrollments: Optional[float] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None

    class Config:
        extra = "allow"
''',

"src/wim_framework/data/loaders.py": '''
from pathlib import Path
import polars as pl


class BaseLoader:
    """Base class for data loaders."""

    def load(self, **kwargs):
        raise NotImplementedError("Subclasses must implement load()")


class StudielinkLoader(BaseLoader):
    """Loader for Studielink data."""

    def load(self, path=None, **kwargs):
        if path is None:
            raise ValueError("A data path is required")

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        if path.suffix == ".csv":
            return pl.read_csv(path)

        if path.suffix in (".xlsx", ".xls"):
            return pl.read_excel(path)

        if path.suffix == ".parquet":
            return pl.read_parquet(path)

        raise ValueError(f"Unsupported file format: {path.suffix}")


class WeeklyCountsLoader(BaseLoader):
    """Loader for weekly enrollment counts."""

    def load(self, path=None, **kwargs):
        return StudielinkLoader().load(path=path, **kwargs)
''',

# ============================================================
# APPLICATIONS
# ============================================================

"src/wim_framework/applications/__init__.py": '''
from .model import (
    BaseApplicationsModel,
    HierarchicalBayesianApplications,
)

__all__ = [
    "BaseApplicationsModel",
    "HierarchicalBayesianApplications",
]
''',

"src/wim_framework/applications/model.py": '''
class BaseApplicationsModel:
    """Base class for applications prediction models."""

    def forecast(self, data, **kwargs):
        raise NotImplementedError


class HierarchicalBayesianApplications(BaseApplicationsModel):
    """Hierarchical Bayesian applications model."""

    def __init__(self, **kwargs):
        self.config = kwargs

    def forecast(self, data, **kwargs):
        """Generate applications forecast."""

        if data is None:
            raise ValueError("Input data cannot be None")

        raise NotImplementedError(
            "Bayesian forecasting implementation is required"
        )
''',

"src/wim_framework/applications/training.py": '''
class ApplicationsModelTrainer:
    """Trainer for applications models."""

    def __init__(self, model):
        self.model = model

    def train(self, data, **kwargs):
        """Train the applications model."""

        if data is None:
            raise ValueError("Training data cannot be None")

        if not hasattr(self.model, "fit"):
            raise NotImplementedError(
                "Model must implement fit() for training"
            )

        return self.model.fit(data, **kwargs)
''',

"src/wim_framework/applications/forecast.py": '''
def forecast_applications(model, data, **kwargs):
    """Generate applications forecast."""

    return model.forecast(data, **kwargs)
''',

# ============================================================
# CONVERSIONS
# ============================================================

"src/wim_framework/conversions/__init__.py": '''
from .model import (
    BaseConversionsModel,
    HierarchicalBinomialConversions,
)

__all__ = [
    "BaseConversionsModel",
    "HierarchicalBinomialConversions",
]
''',

"src/wim_framework/conversions/model.py": '''
class BaseConversionsModel:
    """Base class for conversion prediction models."""

    def forecast(self, data, **kwargs):
        raise NotImplementedError


class HierarchicalBinomialConversions(BaseConversionsModel):
    """Hierarchical binomial conversion model."""

    def __init__(self, **kwargs):
        self.config = kwargs

    def forecast(self, data, **kwargs):
        """Generate conversion forecast."""

        if data is None:
            raise ValueError("Input data cannot be None")

        raise NotImplementedError(
            "Binomial forecasting implementation is required"
        )
''',

"src/wim_framework/conversions/training.py": '''
class ConversionsModelTrainer:
    """Trainer for conversions models."""

    def __init__(self, model):
        self.model = model

    def train(self, data, **kwargs):
        """Train the conversions model."""

        if data is None:
            raise ValueError("Training data cannot be None")

        if not hasattr(self.model, "fit"):
            raise NotImplementedError(
                "Model must implement fit() for training"
            )

        return self.model.fit(data, **kwargs)
''',

"src/wim_framework/conversions/forecast.py": '''
def forecast_conversions(model, data, **kwargs):
    """Generate conversions forecast."""

    return model.forecast(data, **kwargs)
''',

# ============================================================
# PREDICTIONS
# ============================================================

"src/wim_framework/predictions/__init__.py": '''
from .combiner import PredictionsCombiner
from .forecast import forecast_predictions

__all__ = [
    "PredictionsCombiner",
    "forecast_predictions",
]
''',

"src/wim_framework/predictions/combiner.py": '''
class PredictionsCombiner:
    """Combine applications and conversions predictions."""

    def combine(self, applications, conversions, **kwargs):
        """Calculate predicted enrollments."""

        return applications * conversions
''',

"src/wim_framework/predictions/forecast.py": '''
from wim_framework.applications.forecast import forecast_applications
from wim_framework.conversions.forecast import forecast_conversions
from wim_framework.predictions.combiner import PredictionsCombiner


def forecast_predictions(applications, conversions, **kwargs):
    """Generate final enrollment predictions."""

    application_forecast = forecast_applications(
        applications,
        kwargs["applications_data"],
    )

    conversion_forecast = forecast_conversions(
        conversions,
        kwargs["conversions_data"],
    )

    combiner = PredictionsCombiner()

    return combiner.combine(
        application_forecast,
        conversion_forecast,
    )
''',

# ============================================================
# PROFILES
# ============================================================

"src/wim_framework/profiles/__init__.py": '''
from .profile import ForecastProfile
from .loader import ProfileLoader

__all__ = [
    "ForecastProfile",
    "ProfileLoader",
]
''',

"src/wim_framework/profiles/profile.py": '''
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class ForecastProfile(BaseModel):
    """Profile class for forecast configuration."""

    profile_id: str
    description: Optional[str] = None

    # Data loading
    data_loader: str = "studielink"
    data_loader_config: Dict[str, Any] = Field(default_factory=dict)

    # Applications model
    applications_model: str = "hierarchical_bayesian"

    applications_config: Dict[str, Any] = Field(
        default_factory=lambda: {
            "priors_file": "priors/default_applications.xlsx",
            "update_weekly": True,
        }
    )

    # Conversions model
    conversions_model: str = "hierarchical_binomial"

    conversions_config: Dict[str, Any] = Field(
        default_factory=lambda: {
            "track_effects": True,
            "student_type_effects": True,
        }
    )

    # Output settings
    output_format: str = "polars"
    store_to_delta: bool = True
    credible_interval: float = 0.95
''',

"src/wim_framework/profiles/loader.py": '''
from pathlib import Path
import yaml

from .profile import ForecastProfile


class ProfileLoader:
    """Load forecast profiles from YAML files."""

    def __init__(self, profiles_dir):
        self.profiles_dir = Path(profiles_dir)

    def load_profile(self, profile_name):
        """Load profile by name from YAML file."""

        profile_path = self.profiles_dir / f"{profile_name}.yaml"

        if not profile_path.exists():
            raise FileNotFoundError(
                f"Profile not found: {profile_path}"
            )

        with open(profile_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if not isinstance(config, dict):
            raise ValueError("Profile YAML must contain a mapping")

        return ForecastProfile.model_validate(config)
''',

}


# ============================================================
# CREATE ALL FILES
# ============================================================

if __name__ == "__main__":

    for path, content in files.items():
        create_file(path, content)

    print("\nFramework structure created successfully!")
