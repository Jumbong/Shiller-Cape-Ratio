"""
schroders_chart4.py
===================
DRY agent to reproduce Schroders Chart 4:
"Lows in the 12-month trailing S&P P/E ratio during recessions"

Source: Refinitiv, Robert Shiller, Schroders Economics Group, 5 December 2022.

Usage
-----
    from schroders_chart4 import plot_chart4
    from shiller_loader import load_shiller

    df = load_shiller("ie_data.xls")
    fig = plot_chart4(df)
    fig.show()
    fig.write_html("chart4.html")
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator


# ---------------------------------------------------------------------------
# NBER peak and trough months for the recessions covered in the chart.
# ---------------------------------------------------------------------------
NBER_RECESSIONS: list[tuple[str, str, str]] = [
    # (start,        end,          x-axis label)
    ("1929-08-01", "1933-03-01", "Aug 1929-Mar 1933"),
    ("1937-05-01", "1938-06-01", "May 1937-Jun 1938"),
    ("1945-02-01", "1945-10-01", "Feb-Oct 1945"),
    ("1948-11-01", "1949-10-01", "Nov 1948-Oct 1949"),
    ("1953-07-01", "1954-05-01", "Jul 1953-May 1954"),
    ("1957-08-01", "1958-04-01", "Aug 1957-Apr 1958"),
    ("1960-04-01", "1961-02-01", "Apr 1960-Feb 1961"),
    ("1969-12-01", "1970-11-01", "Dec 1969-Nov 1970"),
    ("1973-11-01", "1975-03-01", "Nov 1973-Mar 1975"),
    ("1980-01-01", "1980-07-01", "Jan-Jul 1980"),
    ("1981-07-01", "1982-11-01", "Jul 1981-Nov 1982"),
    ("1990-07-01", "1991-03-01", "Jul 1990-Mar 1991"),
    ("2001-03-01", "2001-11-01", "Mar-Nov 2001"),
    ("2007-12-01", "2009-06-01", "Dec 2007-Jun 2009"),
    ("2020-02-01", "2020-04-01", "Feb-Apr 2020"),
]

# Schroders chart reference date (Dec 2022)
_LATEST_DATE = "2022-12-01"

# Colours matching Schroders style
_BAR_COLOUR    = "#1a2f5e"   # dark navy blue
_AVG_COLOUR    = "#4caf50"   # green
_LATEST_COLOUR = "#00bcd4"   # light blue


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_recession_pe_lows(
    df: pd.DataFrame,
    recessions: list[tuple[str, str, str]] = NBER_RECESSIONS,
    latest_date: str = _LATEST_DATE,
) -> pd.DataFrame:
    """
    Compute the minimum trailing 12-month P/E during each recession.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_shiller() — must contain 'date', 'real_price', 'real_earnings'.
    recessions : list of (start, end, label)
        NBER peak and trough months. The recession window starts after the peak.
    latest_date : str
        Reference date for the "Latest" horizontal line.

    Returns
    -------
    pd.DataFrame with columns: label, pe_min, start, end
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Shiller's earnings already cover the trailing 12 months.
    df["pe"] = df["real_price"] / df["real_earnings"].where(df["real_earnings"] > 0)

    rows = []
    for start, end, label in recessions:
        mask   = (df["date"] > pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
        pe_min = df.loc[mask, "pe"].min()
        if pd.notna(pe_min):
            rows.append({"label": label, "pe_min": pe_min,
                         "start": start, "end": end})

    result = pd.DataFrame(rows, columns=["label", "pe_min", "start", "end"])

    # Latest PE value
    reference = df.loc[df["date"] <= pd.Timestamp(latest_date)].dropna(subset=["pe"])
    result.attrs["pe_latest"] = float(reference["pe"].iloc[-1])
    result.attrs["reference_date"] = reference["date"].iloc[-1]
    result.attrs["pe_avg"] = result["pe_min"].mean()

    return result


def plot_chart4(
    df: pd.DataFrame,
    recessions: list[tuple[str, str, str]] = NBER_RECESSIONS,
    latest_date: str = _LATEST_DATE,
    title: str = "Lows in the 12-month trailing S&P P/E during recessions",
) -> go.Figure:
    """
    Plot the recession lows using Shiller's market series and NBER dates.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_shiller().
    recessions : list of (start, end, label)
        NBER recession periods. Defaults to NBER_RECESSIONS.
    latest_date : str
        Reference date for the "Latest" line (default Dec 2022).
    title : str
        Figure title.

    Returns
    -------
    go.Figure
    """
    data       = compute_recession_pe_lows(df, recessions, latest_date)
    pe_avg     = data.attrs["pe_avg"]
    pe_latest  = data.attrs["pe_latest"]

    fig = go.Figure()

    # -- 1. Bars -----------------------------------------------------------
    fig.add_trace(go.Bar(
        x         = data["label"],
        y         = data["pe_min"],
        name      = "Low in the S&P 12-month trailing P/E ratios",
        marker_color = _BAR_COLOUR,
        hovertemplate = "<b>%{x}</b><br>P/E low: %{y:.1f}<extra></extra>",
    ))

    # -- 2. Average horizontal line ----------------------------------------
    fig.add_hline(
        y          = pe_avg,
        line_color = _AVG_COLOUR,
        line_width = 2,
        annotation_text     = f"Average ({pe_avg:.1f})",
        annotation_position = "top right",
        annotation_font     = dict(color=_AVG_COLOUR, size=10),
    )

    # -- 3. Latest horizontal line -----------------------------------------
    fig.add_hline(
        y          = pe_latest,
        line_color = _LATEST_COLOUR,
        line_width = 2,
        annotation_text     = f"{data.attrs['reference_date']:%b %Y} ({pe_latest:.1f})",
        annotation_position = "top left",
        annotation_font     = dict(color=_LATEST_COLOUR, size=10),
    )

    # -- 4. Layout ---------------------------------------------------------
    fig.update_layout(
        title      = dict(text=title, font=dict(size=13, color="#1a2f5e"), x=0),
        plot_bgcolor  = "white",
        paper_bgcolor = "white",
        yaxis = dict(
            range     = [0, max(25, 1.15 * max(pe_latest, data["pe_min"].max()))],
            dtick     = 5,
            showgrid  = True,
            gridcolor = "rgba(200,200,200,0.3)",
            zeroline  = False,
        ),
        xaxis = dict(
            tickangle = -45,
            showgrid  = False,
        ),
        legend = dict(
            orientation = "h",
            y           = -0.35,
            x           = 0,
            font        = dict(size=10),
        ),
        margin = dict(l=50, r=30, t=70, b=150),
        width  = 850,
        height = 520,
        showlegend = True,
    )

    return fig


def plot_recession_pe_lows(data: pd.DataFrame) -> Figure:
    """Draw the recession comparison as a publication-ready static figure."""
    figure, axis = plt.subplots(figsize=(11.2, 6.5), facecolor="white")
    figure.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.30)
    figure.text(0.09, 0.94, "S&P 500 valuations at recession lows", fontsize=23,
                fontweight="bold", color=_BAR_COLOUR, va="top")
    figure.text(0.09, 0.865, "Minimum trailing 12-month P/E in each recession",
                fontsize=12, color="#546477", va="top")

    average = data.attrs["pe_avg"]
    latest = data.attrs["pe_latest"]
    reference = data.attrs["reference_date"]
    positions = range(len(data))
    axis.bar(positions, data["pe_min"], width=0.72, color=_BAR_COLOUR, zorder=3)
    axis.axhline(average, color="#4d8845", linewidth=1.6, zorder=4,
                 label=f"Recession average  {average:.1f}×")
    axis.axhline(latest, color="#00839a", linewidth=1.6, zorder=4,
                 label=f"{reference:%b %Y} trailing P/E  {latest:.1f}×")
    axis.set_xticks(positions, [label.replace("-", "–") for label in data["label"]],
                    rotation=47, ha="right", rotation_mode="anchor", fontsize=9)
    axis.set_xlim(-0.57, len(data) - 0.43)
    axis.set_ylim(0, max(25, 1.15 * max(latest, data["pe_min"].max())))
    axis.yaxis.set_major_locator(MultipleLocator(5))
    axis.set_ylabel("Trailing P/E", labelpad=10, color="#546477")
    axis.tick_params(axis="both", length=0, pad=7, labelcolor="#546477")
    axis.grid(axis="y", color="#e3e8ed")
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)

    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2,
                fontsize=10, labelcolor="#26364a", borderaxespad=0)
    figure.text(0.09, 0.065, "Sources: Robert Shiller’s monthly workbook and NBER recession dates.",
                fontsize=9, color="#546477")
    return figure


