"""De tabelcontracten zijn Polars-schema's, geen losse Pydantic-rijschemas."""

from wim_framework.corebestand import CorebestandSchema, WIMCorebestandSchema
from wim_framework.applications.schema import ApplicationsSchema
from wim_framework.conversions.schema import ConversionRateSchema
from wim_framework.predictions.schema import ModelPredictionSchema
from wim_framework.posterior.schema import PosteriorSchema

__all__ = [
    "CorebestandSchema", "WIMCorebestandSchema", "ApplicationsSchema",
    "ConversionRateSchema", "ModelPredictionSchema", "PosteriorSchema",
]
