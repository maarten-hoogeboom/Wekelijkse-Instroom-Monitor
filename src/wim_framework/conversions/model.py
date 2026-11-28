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
