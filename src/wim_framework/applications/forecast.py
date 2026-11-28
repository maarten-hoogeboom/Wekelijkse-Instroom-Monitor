from .schema import validate_applications
from wim_framework.corebestand import validate_wim_corebestand


def forecast_applications(model, data, *, group_columns=(), **kwargs):
    """Modelobject met forecast(), of een functie met hetzelfde contract."""
    data = validate_wim_corebestand(data, group_columns)
    function = model.forecast if hasattr(model, "forecast") else model
    return validate_applications(function(data, group_columns=group_columns, **kwargs), group_columns)
