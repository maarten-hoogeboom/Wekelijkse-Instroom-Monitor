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
