"""Load the monthly stock market data from Shiller's Excel workbooks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


# ---------------------------------------------------------------------------
# Column mapping: raw index → (clean_name, description)
# Columns 13 and 15 are empty in the source file and are dropped.
# ---------------------------------------------------------------------------
_COLUMNS: dict[int, tuple[str, str]] = {
    0:  ("date_shiller",               "Raw Shiller decimal date (e.g. 1871.01)"),
    1:  ("price",                      "S&P Composite nominal price index"),
    2:  ("dividend",                   "Nominal dividend per share (annualized)"),
    3:  ("earnings",                   "Nominal earnings per share (annualized)"),
    4:  ("cpi",                        "Consumer Price Index"),
    5:  ("date_fraction",              "Date as year fraction"),
    6:  ("gs10",                       "10-Year Treasury interest rate (GS10)"),
    7:  ("real_price",                 "Real S&P price index (CPI-adjusted)"),
    8:  ("real_dividend",              "Real dividend per share"),
    9:  ("real_tr_price",              "Real Total Return price (dividends reinvested)"),
    10: ("real_earnings",              "Real earnings per share"),
    11: ("real_tr_earnings",           "Real TR scaled earnings per share"),
    12: ("cape",                       "CAPE ratio – Shiller P/E10 (price index)"),
    # 13: empty column – dropped
    14: ("tr_cape",                    "TR CAPE ratio – P/E10 on Total Return index"),
    # 15: empty column – dropped
    16: ("excess_cape_yield",          "Excess CAPE Yield (1/CAPE minus real bond yield)"),
    17: ("monthly_tr_bond_return",     "Monthly Total Return bond (nominal)"),
    18: ("real_tr_bond_return",        "Real Total Return bond"),
    19: ("real_10y_stock_return",      "10-Year annualized real stock return (RETt)"),
    20: ("real_10y_bond_return",       "10-Year annualized real bond return"),
    21: ("real_10y_excess_return",     "10-Year annualized real excess return (stocks minus bonds)"),
}

_DATA_START_ROW = 8
_DEFAULT_WORKBOOK = Path(__file__).resolve().parents[1] / "01_INPUTS" / "ie_data.xls"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_shiller(
    filepath: str | Path = _DEFAULT_WORKBOOK,
    cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Load Shiller's ie_data.xls and return a clean DataFrame.

    Parameters
    ----------
    filepath : str | Path
        Path to ie_data.xls.
    cols : list[str] | None
        Columns to return. None returns all columns.
        Call ``shiller_info()`` to see available column names.

    Returns
    -------
    pd.DataFrame
        - Column ``date``  : ISO string for the first day of each month.
        - All other columns: numeric (Shiller 'NA' → np.nan).
        - Sorted ascending by date, index reset to 0-based integer.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If unknown column names are requested.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # -- 1. Read raw data --------------------------------------------------
    raw = _read_raw(filepath)

    # -- 2. Parse datetime column -----------------------------------------
    raw = _parse_date(raw)

    # -- 3. Cast everything else to float (Shiller 'NA' → NaN) -----------
    numeric_cols = [c for c in raw.columns if c != "date"]
    raw[numeric_cols] = raw[numeric_cols].apply(pd.to_numeric, errors="coerce")

    # -- 4. Drop helper column --------------------------------------------
    raw = raw.drop(columns=["date_shiller", "date_fraction"])
    raw = raw.sort_values("date", ignore_index=True)
    if raw["date"].duplicated().any():
        raise ValueError(f"Duplicate monthly observations in {filepath}")

    # -- 5. Column selection ----------------------------------------------
    if cols is not None:
        _validate_cols(cols, raw.columns.tolist())
        # Always keep date first
        ordered = ["date"] + [c for c in cols if c != "date"]
        raw = raw[[c for c in ordered if c in raw.columns]]

    return raw


def shiller_info() -> pd.DataFrame:
    """Return a DataFrame describing all available columns."""
    rows = [
        {"column": name, "description": description}
        for name, description in _COLUMNS.values()
        if name not in ("date_shiller", "date_fraction")
    ]
    # Insert the constructed `date` column at position 0
    rows.insert(0, {"column": "date", "description": "First day of month (YYYY-MM-DD)"})
    return pd.DataFrame(rows)


def reconstruct_market_series(data: pd.DataFrame, horizon_months: int) -> pd.DataFrame:
    """Reconstruct CAPE and the forward real stock return from their components."""
    monthly = data.set_index("date").asfreq("MS")
    trailing_earnings = monthly["real_earnings"].shift(1).rolling(horizon_months).mean()
    real_total_return = monthly["real_tr_price"].where(monthly["real_tr_price"] > 0)
    forward_growth = real_total_return.shift(-horizon_months) / real_total_return
    rebuilt = pd.DataFrame({
        "cape_reconstructed": monthly["real_price"] / trailing_earnings.where(trailing_earnings > 0),
        "real_10y_stock_return_reconstructed": forward_growth.pow(12 / horizon_months) - 1,
    })
    return data.join(rebuilt, on="date")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _read_raw(filepath: Path) -> pd.DataFrame:
    """Read the raw Data sheet, keep only mapped columns, name them."""
    raw = pd.read_excel(filepath, sheet_name="Data", header=None, engine="xlrd")
    # The 2023 workbook has a second Date column before the market series.
    headers = raw.iloc[_DATA_START_ROW - 1]
    price_columns = headers.index[headers.eq("P")]
    if len(price_columns) != 1:
        raise ValueError(f"Could not identify the Shiller Data sheet layout in {filepath}")
    offset = price_columns[0] - 1
    positions = [0 if index == 0 else index + offset for index in _COLUMNS]
    if positions[-1] >= raw.shape[1] or headers.iloc[12 + offset] != "CAPE":
        raise ValueError(f"Unsupported Shiller Data sheet layout in {filepath}")
    df = raw.iloc[_DATA_START_ROW:, positions].copy()
    df.columns = [name for name, _ in _COLUMNS.values()]

    df = df[pd.to_numeric(df["date_shiller"], errors="coerce").notna()]
    return df.reset_index(drop=True)


def _parse_date(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Shiller decimal date (1871.01) to ISO string '1871-01-01'.

    Stored as str (object dtype) so Excel can display pre-1900 dates
    correctly. Excel's date system only supports dates from 1900-01-01;
    earlier dates stored as datetime64 appear as '1/0/1900'.
    """
    def _to_str(x: float) -> str:
        year  = int(x)
        month = int(round((x - year) * 100))
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid Shiller month: {x}")
        return f"{year:04d}-{month:02d}-01"

    decimal = pd.to_numeric(df["date_shiller"], errors="coerce")
    df.insert(0, "date", decimal.apply(_to_str).astype("object"))
    return df


def _validate_cols(requested: Sequence[str], available: list[str]) -> None:
    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(
            f"Unknown column(s): {sorted(unknown)}\n"
            f"Available: {sorted(available)}"
        )
