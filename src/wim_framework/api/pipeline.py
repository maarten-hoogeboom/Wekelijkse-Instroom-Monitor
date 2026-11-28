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
