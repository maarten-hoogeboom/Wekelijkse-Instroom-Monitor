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
