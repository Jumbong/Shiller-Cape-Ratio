# Shiller CAPE ratio and long-run stock returns

Python implementation of the standard CAPE regression in Jeremy J. Siegel's
*The Shiller CAPE Ratio: A New Look* (2016). The project recreates Figure 1
with Shiller's monthly market data and extends the fitted model through the
latest CAPE observation in the official workbook. The figures cover CAPE,
long-term stock returns, nominal interest rates and recession valuations.
[Medium article](https://medium.com/@jumbongjunior/the-cape-ratio-still-works-but-the-market-has-changed-135537e22813)

## Usage

Tested with Python 3.13. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python 02_CODES/launch.py
```

The CAPE analysis uses the official `01_INPUTS/ie_data.xls` workbook
downloaded on November 30, 2026. The NVIDIA figures use reported annual
revenue from `01_INPUTS/nvidia_revenue.csv`. The script saves the figures
and tables to `03_OUTPUTS/`. [Official Shiller data page](https://shillerdata.com/)

## Project structure

- [01_INPUTS](01_INPUTS/) contains the official Shiller workbook, the NVIDIA revenue series and the reference for the Siegel article.
- [02_CODES](02_CODES/) contains the loader, statistical models, chart functions and `launch.py`.
- [03_OUTPUTS](03_OUTPUTS/) contains the figures and six CSV tables. Download or open the HTML files locally with an internet connection to load Plotly.

## Publication figures

- [S&P 500 valuations at recession lows (PNG)](03_OUTPUTS/02_recession_pe_lows.png)
- NVIDIA annual revenue, FY2016–FY2026. [Linear scale (PNG)](03_OUTPUTS/05_nvidia_revenue.png) · [Logarithmic scale (PNG)](03_OUTPUTS/05_nvidia_revenue_log.png)

## Method and results

- The model regresses the annualized real total stock return over the next ten years on `log10(CAPE)`. Training uses 1,488 starting months from January 1881 through December 2004, with outcomes realized through December 2014. The coefficients stay fixed for the retrospective forecasts beginning in January 2005.
- The [monthly data](03_OUTPUTS/shiller_monthly.csv) include two reconstructed series alongside Shiller's published values. CAPE is the real price divided by the mean real earnings of the preceding 120 months. The forward real stock return is the annualized growth in the real total return index over the next 120 months. The figures and regressions use the published series. The published November 2026 CAPE is available while October earnings, required for its reconstruction, are blank.
- The [historical figure](03_OUTPUTS/03_siegel_figure_1.html) covers 1881–2014. The [extended figure](03_OUTPUTS/07_cape_return_forecasts.html) shows additional realized returns as they become available through the end of the data. A forecast can be made from CAPE as soon as the starting month's ratio is available. The corresponding realized return requires data ten years later.
- The [model metrics](03_OUTPUTS/cape_model_metrics.csv) report a November 2026 CAPE of **39.37** and a model-implied ten-year real annualized return of **−1.25%**. November 2016 is the latest starting month with a complete ten-year realized return, at **11.35%** annualized.
- The November 2026 workbook yields an R² of **35.25%** and a January 2015 forecast of **1.90%**. Siegel reports **34.98%** and **2.20%** with a January 2015 CAPE of **25.04**. The workbook used here gives a January 2015 CAPE of **26.49** and a different fit based on revised historical data.
- The fitted equation from the supplied data is `RET_t = 0.2791 − 0.1828 log10(CAPE_t)`, or equivalently `RET_t = 0.2791 − 0.0794 ln(CAPE_t)`. The natural-log coefficient corrects the decimal point in the Medium equation.
- The [coefficient table](03_OUTPUTS/cape_model_coefficients.csv) reports Newey–West HAC standard errors with 119 monthly lags for overlapping ten-year returns and with the automatic 7-lag setting. The latter reproduces the t-statistics quoted in Medium (16.67 and −13.30).
- The [augmented Dickey–Fuller tests](03_OUTPUTS/stationarity_adf.csv) include the first difference of log-CAPE and compare two samples. Rejection at 5% for the CAPE level depends on the sample. Its p-value is 0.0411 for January 1881 to November 2016, when both CAPE and the ten-year outcome are available, and 0.0507 in the 1881–2004 training sample.
- CSV returns are decimals and chart returns are percentages.
- The additional figures show CAPE history, CAPE against nominal long-term rates and the minimum trailing P/E in each of 15 NBER recessions. The recession calculation divides price by the trailing annual earnings in Shiller's workbook and uses the month after each NBER peak through the trough. The comparison line uses the latest month with earnings data, September 2026, when the trailing P/E was 25.95.

## Sources and license

The project code is available under the [MIT license](LICENSE). The source data
and reference article retain their respective terms.

- Siegel, J. J. (2016). *The Shiller CAPE Ratio: A New Look*. Financial Analysts Journal, 72(3), 41–50. [Publisher and DOI](https://doi.org/10.2469/faj.v72.n3.1)
- Shiller, R. J. *U.S. stock price, earnings and dividends, interest rates and CAPE since 1871*. [Shiller Data](https://shillerdata.com/)
- NBER. *US Business Cycle Expansions and Contractions*. [NBER recession dates](https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions)
