"""Plot the learning curves, the learning rates and the sampling temperatures."""

import altair as alt

from cs8001.charts.common import METHODS, get_interval, get_rates, make_table, save_chart


def main() -> None:
    """Print the table and draw the chart."""
    sft = get_rates(METHODS["SFT"])
    points = []
    for method, steps in {"GRPO": [92, 184, 276, 368], "Online RFT": [184, 368], "GRPO on half the training set": [92, 184],
                          "Random reward": [184, 276, 368]}.items():
        points += [("Epochs", method, 0, sft)]
        points += [("Epochs", method, step / 184, get_rates([f"{run.rpartition('_')[0]}_{step}" for run in METHODS[method]]))
                   for step in steps]
    points += [("Learning rate", method, rate, get_rates(runs)) for method, rate, runs in [
        ("GRPO", 5e-7, ["grpo_lr5e-7_seed0_368", "grpo_lr5e-7_seed1_368"]),
        ("GRPO", 1e-6, METHODS["GRPO"]),
        ("GRPO", 2e-6, ["grpo_lr2e-6_seed0_368"]),
        ("Online RFT", 2.5e-7, ["online_rft_lr2.5e-7_seed0_368", "online_rft_lr2.5e-7_seed1_368"]),
        ("Online RFT", 5e-7, ["online_rft_lr5e-7_seed0_368", "online_rft_lr5e-7_seed1_368"]),
        ("Online RFT", 1e-6, METHODS["Online RFT"]),
        ("Online RFT", 2e-6, ["online_rft_lr2e-6_seed0_368"])]]
    for method in ("GRPO", "SFT"):
        points += [("Temperature", method, temperature, get_rates([f"{run}_T{temperature}" for run in METHODS[method]]))
                   for temperature in (0, 0.2, 0.4, 0.6, 0.8)]
        points += [("Temperature", method, 1, get_rates(METHODS[method]))]
    table = make_table([{"parameter": parameter, "method": method, "x": float(x), **get_interval(values, 2)}
                        for parameter, method, x, values in points])

    panels = []
    for parameter, scale, labels in [("Epochs", "linear", "~g"), ("Learning rate", "log", "~e"), ("Temperature", "linear", "~g")]:
        rows = table.filter(parameter=parameter)
        base = alt.Chart(rows).encode(
            x=alt.X("x:Q", title=parameter, scale=alt.Scale(type=scale, nice=False),
                    axis=alt.Axis(values=rows["x"].unique().to_list(), format=labels)),
            color=alt.Color("method:N", sort=None, title=None))
        panels.append(base.mark_area(opacity=0.2).encode(y=alt.Y("low:Q", title="Pass@1 (%)"), y2="high:Q")
                      + base.mark_line(point=True).encode(y="mean:Q"))
    save_chart(alt.hconcat(*panels).resolve_scale(y="shared"), "parameters")


if __name__ == "__main__":
    main()
