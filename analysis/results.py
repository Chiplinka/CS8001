"""Compare every method with SFT on the validation problems."""

import altair as alt
import polars as pl

from common import (BEAM8, METHODS, draw_groups, draw_intervals, get_interval, get_percent, get_rates, make_table, save_chart,
                    scale_colors, subtract)

NO_PASS16 = ["PPO", "GRPO on half the training set"]

sft = get_rates(METHODS["SFT"])
rows = []
for method, runs in METHODS.items():
    values = get_rates(runs)
    gain = {} if method == "SFT" else get_interval(subtract(values, sft))
    rows.append({
        "method": method, "runs": ", ".join(str(get_percent(get_rates([run]))) for run in runs), **get_interval(values),
        **{f"gain_{key}": gain.get(key) for key in ("mean", "low", "high")},
        "beam8": get_percent(get_rates(BEAM8[method], decoding="beam8")) if method in BEAM8 else None,
        "pass16": None if method in NO_PASS16 else get_percent(get_rates(runs, any_sample=True))})
table = make_table(rows).filter(pl.col("method") != "GRPO on half the training set")

color = alt.Color("method:N", scale=scale_colors(table["method"].to_list()), legend=None)
accuracy = table.select("method", pl.col("beam8").alias("Beam-8"), pl.col("pass16").alias("Pass@16")).unpivot(
    index="method", variable_name="metric")
opacity = alt.Opacity("metric:N", scale=alt.Scale(domain=["Beam-8", "Pass@16"], range=[1, 0.5]),
                      legend=alt.Legend(title=None, orient="top"))
chart = alt.hconcat(
    draw_intervals(table, "method", color, "Pass@1 (%)", [0, 40]).properties(width=170, height=200),
    draw_intervals(table, "method", color, "Gain over SFT (points)", [-20, 30], "gain_", False
                   ).properties(width=170, height=200),
    draw_groups(accuracy, "method", "metric", color, "Accuracy (%)", [0, 55], False, opacity=opacity
                ).properties(width=170, height=200)).resolve_legend(opacity="independent")
save_chart(chart, "results")
