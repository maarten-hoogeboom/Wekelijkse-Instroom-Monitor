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
