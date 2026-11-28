from .schema import validate_conversion_rates
from wim_framework.corebestand import validate_wim_corebestand


def forecast_conversions(model, data, *, group_columns=(), **kwargs):
    data = validate_wim_corebestand(data, group_columns)
    function = model.forecast if hasattr(model, "forecast") else model
    return validate_conversion_rates(function(data, group_columns=group_columns, **kwargs), group_columns)
