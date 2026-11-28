import pytest
import polars as pl

from wim_framework.api import forecast_pipeline, applications_registry
from wim_framework.profiles import ForecastProfile
from wim_framework.corebestand import validate_wim_corebestand
from wim_framework.prior import prior_to_track_tables, add_trackgroup_id
from wim_framework.predictions import combine_independent_moments
from wim_framework.conversions import validate_conversion_rates


def make_core():
    return pl.DataFrame({
        "study_year": [2026, 2026, 2026],
        "program_id": [100, 100, 100],
        "trackgroup_id": ["t1", "t1", "t1"],
        "fixus": [False, False, False],
        "vcode": [10, 10, 10],
        "status": ["enrolled", "requested", "withdrawn"],
        "count": [60, 30, 10],
        "origin": ["NL", "NL", "NL"],
        "custom_category": ["new", "new", "new"],
    })


def make_prior():
    return pl.DataFrame({
        "study_year": [2026], "program_id": [100], "trackgroup_id": ["t1"],
        "fixus": [False], "prior_mean": [70.0], "prior_var": [25.0],
        "origin": ["NL"], "custom_category": ["new"],
    })


@pytest.mark.parametrize("groups", [[], ["origin"], ["custom_category"], ["origin", "custom_category"]])
def test_pipeline_and_week_grid(groups):
    result = forecast_pipeline(make_core(), make_prior(), ForecastProfile(profile_id="test", group_columns=groups))
    assert result.applications.height == 1
    assert result.applications["application_count"][0] == 100.0
    assert result.applications["application_var"][0] == 100.0
    assert result.conversion_rates["p_estimated"][0] == pytest.approx(61 / 102)
    assert result.posterior.height == 55
    assert result.posterior["vcode"].to_list() == list(range(1, 56))
    assert result.posterior["prediction_available"].sum() == 1
    absent = result.posterior.filter(pl.col("vcode") == 11)
    assert absent["posterior_mean"][0] == 70.0
    assert absent["posterior_var"][0] == 25.0
    observed = result.posterior.filter(pl.col("vcode") == 10)
    mu_m = result.model_prediction["model_prediction_mean"][0]
    var_m = result.model_prediction["model_prediction_var"][0]
    assert observed["posterior_mean"][0] == pytest.approx((25 * mu_m + var_m * 70) / (25 + var_m))
    assert observed["posterior_var"][0] == pytest.approx(25 * var_m / (25 + var_m))


def test_independent_product_variance():
    keys = make_core().select("study_year", "program_id", "trackgroup_id", "fixus", "vcode").unique()
    apps = keys.with_columns(pl.lit(100.0).alias("application_count"), pl.lit(9.0).alias("application_var"))
    rates = keys.with_columns(pl.lit(0.5).alias("p_estimated"), pl.lit(0.01).alias("p_var"))
    prediction = combine_independent_moments(apps, rates)
    assert prediction["model_prediction_mean"][0] == 50.0
    assert prediction["model_prediction_var"][0] == pytest.approx(9 * .01 + 9 * .5**2 + .01 * 100**2)
    with pytest.raises(ValueError, match="sleutels sluiten niet aan"):
        combine_independent_moments(apps, rates.with_columns(pl.lit(11).alias("vcode")))


@pytest.mark.parametrize("column,value", [
    ("vcode", 0), ("vcode", 56), ("vcode", 1.5),
    ("count", -1), ("status", "unknown"), ("count", None),
])
def test_invalid_core(column, value):
    with pytest.raises(ValueError):
        validate_wim_corebestand(make_core().with_columns(pl.lit(value).alias(column)))


def test_missing_custom_dimension():
    profile = ForecastProfile(profile_id="test", group_columns=["missing_column"])
    with pytest.raises(ValueError, match="missing_column"):
        forecast_pipeline(make_core(), make_prior(), profile)


def test_dimensioned_prior_required():
    with pytest.raises(ValueError, match="origin"):
        forecast_pipeline(make_core(), make_prior().drop("origin"),
                          ForecastProfile(profile_id="test", group_columns=["origin"]))


def test_alias_mapping_preserves_custom_dimensions():
    raw = make_prior().drop("trackgroup_id").with_columns(
        pl.lit("source_track").alias("track_id_type"), pl.lit("t1;t2").alias("track_id"),
    )
    prior, mapping = prior_to_track_tables(raw, ["origin", "custom_category"])
    assert "custom_category" in prior.columns
    assert mapping.height == 2
    core = make_core().drop("trackgroup_id").with_columns(pl.lit("t2").alias("source_track"))
    result = add_trackgroup_id(core, mapping, ["origin", "custom_category"])
    assert result["trackgroup_id"].to_list() == ["t1", "t1", "t1"]
    assert result["count"].sum() == 100


def test_reject_non_finite_probability_variance():
    keys = make_core().select("study_year", "program_id", "trackgroup_id", "fixus", "vcode").unique()
    for variance in (float("nan"), float("inf"), -0.1, 0.3):
        rates = keys.with_columns(pl.lit(0.5).alias("p_estimated"), pl.lit(variance).alias("p_var"))
        with pytest.raises(ValueError):
            validate_conversion_rates(rates)


def test_empty_core_uses_prior_for_all_weeks():
    result = forecast_pipeline(make_core().head(0), make_prior())
    assert result.applications.is_empty()
    assert result.model_prediction.is_empty()
    assert result.posterior.height == 55
    assert not result.posterior["prediction_available"].any()


def test_custom_function_registration():
    def custom(core, *, group_columns=(), variance=0.0):
        keys = ["study_year", "program_id", "trackgroup_id", "fixus", *group_columns, "vcode"]
        return core.select(keys).unique().with_columns(
            pl.lit(10.0).alias("application_count"), pl.lit(variance).alias("application_var"),
        )
    applications_registry.register_function("test_custom", custom, replace=True)
    profile = ForecastProfile(profile_id="test", applications_model="test_custom",
                              applications_config={"variance": 2.0})
    result = forecast_pipeline(make_core(), make_prior(), profile)
    assert result.applications["application_count"][0] == 10.0
    assert result.applications["application_var"][0] == 2.0
