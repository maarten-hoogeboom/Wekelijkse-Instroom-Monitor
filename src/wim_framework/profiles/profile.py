from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from wim_framework.schema import normalize_group_columns, prediction_keys


class ForecastProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    profile_id: str = Field(min_length=1)
    description: str | None = None
    study_year: int | None = Field(default=None, ge=2000)

    # []: alleen de vaste sleutels. Iedere extra kolomnaam is toegestaan.
    group_columns: list[str] = Field(default_factory=list)

    data_loader: str = "studielink"
    data_loader_config: dict[str, Any] = Field(default_factory=dict)
    priors_file: str | None = None

    applications_model: str = "simple_counts"
    applications_config: dict[str, Any] = Field(default_factory=dict)
    conversions_model: str = "beta_binomial"
    conversions_config: dict[str, Any] = Field(default_factory=dict)
    prediction_function: str = "independent_moments"
    prediction_config: dict[str, Any] = Field(default_factory=dict)
    posterior_function: str = "normal_normal"
    posterior_config: dict[str, Any] = Field(default_factory=dict)

    output_format: Literal["polars"] = "polars"
    # Opslag is geen onderdeel van de generieke forecast-pipeline.
    store_to_delta: bool = False
    credible_interval: float = Field(default=0.95, gt=0, lt=1)

    @field_validator("group_columns", mode="before")
    @classmethod
    def validate_group_columns(cls, value):
        return normalize_group_columns(value)

    @property
    def key_columns(self) -> list[str]:
        return prediction_keys(self.group_columns)
