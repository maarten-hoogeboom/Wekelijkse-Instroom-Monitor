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
