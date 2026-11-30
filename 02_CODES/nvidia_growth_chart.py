"""Publication figures for NVIDIA's reported fiscal-year revenue."""

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, StrMethodFormatter


_NAVY = "#182d4e"
_GREEN = "#517715"
_MUTED = "#546477"
_GRID = "#e3e8ed"


def plot_nvidia_revenue(data: pd.DataFrame, logarithmic: bool = False) -> Figure:
    """Plot annual revenue in billions of US dollars."""
    data = data.sort_values("fiscal_year")
    years = data["fiscal_year"].to_numpy()
    revenue = data["revenue_usd_millions"].to_numpy() / 1000
    growth = revenue[-1] / revenue[0]
    figure, axis = plt.subplots(figsize=(11.2, 6), facecolor="white")
    figure.subplots_adjust(left=0.105, right=0.96, top=0.77, bottom=0.19)
    figure.text(0.105, 0.94, "NVIDIA annual revenue", fontsize=25,
                fontweight="bold", color=_NAVY, va="top")
    scale = "Logarithmic scale" if logarithmic else "Linear scale"
    figure.text(0.105, 0.863,
                f"FY{years[0]}–FY{years[-1]}  ·  USD billions  ·  {scale}",
                fontsize=12, color=_MUTED, va="top")

    if logarithmic:
        axis.set_yscale("log")
        axis.set_ylim(revenue[0] * 0.74, revenue[-1] * 1.48)
        axis.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200]))
        axis.plot(years, revenue, color=_NAVY, linewidth=2.5, marker="o",
                  markersize=5, zorder=3)
        axis.scatter(years[-1], revenue[-1], color=_GREEN, s=80, zorder=4)
        annotated = [0, len(years) - 1]
    else:
        axis.set_ylim(0, revenue[-1] * 1.15)
        axis.bar(years, revenue, width=0.68, zorder=3,
                 color=[_NAVY] * (len(years) - 1) + [_GREEN])
        annotated = range(len(years))

    for index in annotated:
        final = index == len(years) - 1
        axis.annotate(f"{revenue[index]:.1f}", (years[index], revenue[index]),
                      xytext=(0, 7), textcoords="offset points",
                      ha="center", va="bottom", fontsize=10,
                      color=_GREEN if final else _NAVY,
                      fontweight="bold" if final else "normal")

    figure.text(0.96, 0.94, f"{growth:.0f}×", ha="right", va="top",
                fontsize=25, color=_GREEN, fontweight="bold")
    figure.text(0.96, 0.863, f"FY{years[0]} revenue", ha="right", va="top",
                fontsize=11, color=_MUTED)
    axis.set_xticks(years)
    axis.set_xlim(years[0] - 0.65, years[-1] + 0.65)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axis.grid(axis="y", color=_GRID)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", which="both", length=0, pad=8, labelcolor=_MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.text(0.105, 0.055, "Source: NVIDIA annual reports (SEC Form 10-K).",
                fontsize=9, color=_MUTED)
    return figure
