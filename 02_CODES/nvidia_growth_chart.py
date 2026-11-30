"""Plot NVIDIA's annual revenue in billions of US dollars."""

import pandas as pd
import plotly.graph_objects as go


def plot_nvidia_revenue(data: pd.DataFrame) -> go.Figure:
    years = "FY" + data["fiscal_year"].astype(str)
    revenue = data["revenue_usd_millions"] / 1000
    growth = revenue.iloc[-1] / revenue.iloc[0]
    figure = go.Figure(go.Bar(
        x=years,
        y=revenue,
        text=revenue.map(lambda value: f"${value:,.2f}B"),
        textposition="outside",
        marker_color="#1a2f5e",
        hovertemplate="%{x}<br>Revenue: $%{y:,.3f}B<extra></extra>",
    ))
    figure.update_layout(
        title=dict(text=f"NVIDIA annual revenue, {years.iloc[0]}–{years.iloc[-1]}", x=0),
        template="plotly_white",
        xaxis=dict(title="Fiscal year", type="category"),
        yaxis=dict(title="Revenue (USD billions)", range=[0, revenue.max() * 1.2]),
        margin=dict(l=80, r=45, t=80, b=70),
        width=950,
        height=500,
    )
    figure.add_annotation(
        x=years.iloc[-1],
        y=revenue.iloc[-1],
        text=f"{growth:.0f}× {years.iloc[0]} revenue",
        ax=-105,
        ay=-35,
        arrowhead=2,
    )
    return figure
