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
