from wim_framework.predictions.schema import validate_model_prediction
from wim_framework.prior.schema import validate_trackgroups
from .schema import validate_posterior
from .normal_normal import combine_normal_normal


def forecast_posterior(model_prediction, prior, *, group_columns=(), function=None, **kwargs):
    model_prediction = validate_model_prediction(model_prediction, group_columns)
    prior = validate_trackgroups(prior, group_columns)
    function = function or combine_normal_normal
    result = function(model_prediction, prior, group_columns=group_columns, **kwargs)
    return validate_posterior(result, group_columns)
