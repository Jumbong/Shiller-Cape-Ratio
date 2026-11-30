"""Fit the standard CAPE regression and run exploratory stationarity tests."""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from ols_lm import lm


TRAIN_START = "1881-01-01"
FORECAST_START = "2005-01-01"
PAPER_END = "2014-12-01"
RETURN_HORIZON_MONTHS = 120


def fit_cape_model(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Estimate Siegel's standard CAPE specification on monthly data."""
    columns = ["date", "cape", "real_10y_stock_return"]
    sample = data.loc[
        (data["date"] >= TRAIN_START) & (data["cape"] > 0), columns
    ].copy()
    # Keep forecast dates even when the corresponding return has yet to mature.
    train = sample.loc[sample["date"] < FORECAST_START].dropna().copy()
    forecast = sample.loc[sample["date"] >= FORECAST_START].copy()
    expected_months = pd.date_range(TRAIN_START, FORECAST_START, freq="MS")[:-1]
    if not pd.DatetimeIndex(train["date"]).equals(expected_months):
        raise ValueError("The monthly estimation sample must cover January 1881 to December 2004.")
    if forecast.empty:
        raise ValueError("The workbook must contain CAPE observations from January 2005 onward.")

    for frame in (train, forecast):
        frame["log10_cape"] = np.log10(frame["cape"])
    result = lm(
        y=train["real_10y_stock_return"],
        X=train["log10_cape"],
        y_name="RET_t",
        x_names=["log10(CAPE_t)"],
        X_forecast=forecast["log10_cape"],
        n_lags=RETURN_HORIZON_MONTHS - 1,
    )
    train["fitted_return"] = result["fitted"].to_numpy()
    forecast["forecast_return"] = result["forecast"].to_numpy()
    return train, forecast, result


def stationarity_tests(train: pd.DataFrame) -> pd.DataFrame:
    """Run ADF tests on the same monthly sample as the CAPE regression."""
    rows = []
    for name in ("cape", "log10_cape", "real_10y_stock_return"):
        statistic, p_value, lags, nobs, critical, _ = adfuller(
            train[name], autolag="AIC"
        )
        rows.append({
            "series": name,
            "adf_statistic": statistic,
            "p_value": p_value,
            "lags": lags,
            "observations": nobs,
            **{f"critical_value_{level}": value for level, value in critical.items()},
        })
    return pd.DataFrame(rows)
