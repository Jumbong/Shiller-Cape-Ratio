"""Generate the CAPE study's tables and figures."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from cape_crisis_chart import plot_cape_crises
from cape_interest_chart import plot_cape_interest
from cape_model import (
    FORECAST_START,
    PAPER_END,
    RETURN_HORIZON_MONTHS,
    fit_cape_model,
    stationarity_tests,
)
from cape_pe10_chart import plot_cape_pe10
from data_cleaning import load_shiller, reconstruct_market_series
from nvidia_growth_chart import plot_nvidia_revenue
from schroders_chart4 import compute_recession_pe_lows, plot_chart4, plot_recession_pe_lows
from shiller_figure import plot_shiller_figure1


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "01_INPUTS"
OUTPUTS = ROOT / "03_OUTPUTS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUTS / "ie_data.xls")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    args = parser.parse_args()

    data = load_shiller(args.input)
    data["date"] = pd.to_datetime(data["date"])
    data = reconstruct_market_series(data, RETURN_HORIZON_MONTHS)
    train, forecast, model = fit_cape_model(data)
    _, _, model_automatic_lags = fit_cape_model(data, n_lags=None)
    latest_date = data["date"].iloc[-1].strftime("%Y-%m-%d")
    recessions = compute_recession_pe_lows(data, latest_date=latest_date)
    adf = pd.concat([
        stationarity_tests(data).assign(sample="observed_returns"),
        stationarity_tests(train).assign(sample="training"),
    ], ignore_index=True)
    historical = forecast.loc[forecast["date"] <= PAPER_END].copy()
    jan_2015 = forecast.loc[forecast["date"].eq("2015-01-01")]
    if historical.empty or jan_2015.empty:
        raise ValueError("The study requires CAPE data for 2005–2014 and January 2015.")
    jan_2015 = jan_2015.iloc[0]
    latest_cape = forecast.iloc[-1]
    returns = pd.concat([train, forecast], ignore_index=True)
    latest_realized = returns.dropna(subset=["real_10y_stock_return"]).iloc[-1]
    historical["real_10y_stock_return"] = float("nan")

    figures = {
        "01_cape_market_peaks": plot_cape_crises(data),
        "02_recession_pe_lows": plot_chart4(data, latest_date=latest_date),
        "03_siegel_figure_1": return_figure(
            train, historical,
            "CAPE and 10-year real stock returns, 1881–2014<br>"
            "<sup>Siegel (2016), Figure 1 · OLS fit through 2004 · Forecasts from 2005</sup>",
        ),
        "04_cape_history": plot_cape_pe10(data),
        "06_cape_and_interest_rates": plot_cape_interest(data),
        "07_cape_return_forecasts": return_figure(
            train, forecast,
            "CAPE and 10-year real stock returns through "
            f"{forecast['date'].iloc[-1]:%b %Y}<br>"
            "<sup>Fixed 1881–2004 fit · Forecasts for CAPE months from 2005</sup>",
        ),
    }

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        if isinstance(figure, matplotlib.figure.Figure):
            figure.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(figure)
        else:
            figure.write_html(output / f"{name}.html", include_plotlyjs="cdn", div_id=name)

    nvidia = pd.read_csv(INPUTS / "nvidia_revenue.csv")
    publication_figures = {
        "02_recession_pe_lows": plot_recession_pe_lows(recessions),
        "05_nvidia_revenue": plot_nvidia_revenue(nvidia),
        "05_nvidia_revenue_log": plot_nvidia_revenue(nvidia, logarithmic=True),
    }
    for name, figure in publication_figures.items():
        figure.savefig(output / f"{name}.png", dpi=240)
        plt.close(figure)

    data.to_csv(output / "shiller_monthly.csv", index=False, date_format="%Y-%m-%d")
    adf.to_csv(output / "stationarity_adf.csv", index=False, date_format="%Y-%m-%d")
    recessions.to_csv(output / "recession_pe_lows.csv", index=False)
    returns.to_csv(output / "cape_return_forecasts.csv", index=False, date_format="%Y-%m-%d")
    coefficient_tables = []
    for fit in (model, model_automatic_lags):
        table = pd.DataFrame({
            "coefficient": fit["coefficients"],
            "hac_lags": fit["n_lags_hac"],
            "hac_standard_error": fit["std_errors"],
            "hac_t_statistic": fit["t_stats"],
            "hac_p_value": fit["p_values"],
        })
        coefficient_tables.append(table)
    pd.concat(coefficient_tables).rename_axis("term").to_csv(
        output / "cape_model_coefficients.csv"
    )

    metrics = pd.DataFrame([
        ("observations", model["n_obs"], pd.NaT),
        ("r_squared", model["r2"], pd.NaT),
        ("hac_lags", model["n_lags_hac"], pd.NaT),
        ("jan_2015_cape", jan_2015["cape"], jan_2015["date"]),
        ("jan_2015_forecast_return", jan_2015["forecast_return"], jan_2015["date"]),
        ("latest_cape", latest_cape["cape"], latest_cape["date"]),
        ("latest_forecast_return", latest_cape["forecast_return"], latest_cape["date"]),
        ("latest_realized_10y_return", latest_realized["real_10y_stock_return"], latest_realized["date"]),
        ("latest_trailing_pe", recessions.attrs["pe_latest"], recessions.attrs["reference_date"]),
    ], columns=["metric", "value", "observation_date"])
    metrics.to_csv(output / "cape_model_metrics.csv", index=False, date_format="%Y-%m-%d")

    print(model["equation"])
    print(f"January 2015 forecast: {jan_2015['forecast_return']:.2%}")
    print(f"{latest_cape['date']:%B %Y}: CAPE {latest_cape['cape']:.2f}, "
          f"annualized real return forecast {latest_cape['forecast_return']:.2%}")
    print(f"Outputs saved to {output.resolve()}")


def return_figure(train: pd.DataFrame, forecast: pd.DataFrame, title: str):
    return plot_shiller_figure1(
        dates_train=train["date"],
        actual_train=train["real_10y_stock_return"] * 100,
        fitted_train=train["fitted_return"] * 100,
        dates_test=forecast["date"],
        actual_test=forecast["real_10y_stock_return"] * 100,
        forecast_test=forecast["forecast_return"] * 100,
        cape=pd.concat([train["cape"], forecast["cape"]]),
        dates_cape=pd.concat([train["date"], forecast["date"]]),
        split_date=FORECAST_START,
        title=title,
    )


if __name__ == "__main__":
    main()
