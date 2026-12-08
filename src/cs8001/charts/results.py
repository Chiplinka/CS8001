"""Compare every method with SFT on the validation problems."""

import altair as alt
import polars as pl

from cs8001.charts.common import (METHODS, draw_groups, draw_intervals, get_interval, get_percent, get_rates, make_table,
                                  save_chart, subtract)


def main() -> None:
    """Print the table and draw the chart."""
    sft = get_rates(METHODS["SFT"])
    rows = []
    for method, runs in METHODS.items():
        values = get_rates(runs)
        gain = {} if method == "SFT" else get_interval(subtract(values, sft))
        rows.append({
            "method": method, "runs": ", ".join(str(get_percent(get_rates([run]))) for run in runs), **get_interval(values),
            **{f"gain_{key}": gain.get(key) for key in ("mean", "low", "high")},
            "Beam-8": get_percent(get_rates(runs, decoding="beam8"))
            if method in ("SFT", "GRPO", "DAPO", "Online RFT") else None,
            "Pass@16": get_percent(get_rates(runs, any_sample=True))})
    table = make_table(rows).filter(pl.col("method") != "GRPO on half the training set")
    save_chart(alt.hconcat(
        draw_intervals(table, "method", "Pass@1 (%)"),
        draw_intervals(table, "method", "Gain over SFT (points)", "gain_"),
        draw_groups(table, "method", ["Beam-8", "Pass@16"])).resolve_scale(color="independent"), "results")


if __name__ == "__main__":
    main()
