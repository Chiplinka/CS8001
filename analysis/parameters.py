"""Plot the learning curves, the learning rates and the sampling temperatures."""

import altair as alt

from common import METHODS, get_interval, get_rates, make_table, save_chart, scale_colors

CURVES = {"GRPO": [92, 184, 276, 368], "Online RFT": [184, 368], "GRPO on half the training set": [92, 184],
          "Random reward": [184, 276, 368]}
LEARNING_RATES = {
    "GRPO": {5e-7: ["grpo_lr5e-7_seed0_368", "grpo_lr5e-7_seed1_368"], 1e-6: METHODS["GRPO"], 2e-6: ["grpo_lr2e-6_seed0_368"]},
    "Online RFT": {2.5e-7: ["online_rft_lr2.5e-7_seed0_368", "online_rft_lr2.5e-7_seed1_368"],
                   5e-7: ["online_rft_lr5e-7_seed0_368", "online_rft_lr5e-7_seed1_368"],
                   1e-6: METHODS["Online RFT"], 2e-6: ["online_rft_lr2e-6_seed0_368"]},
}
TEMPERATURES = [0, 0.2, 0.4, 0.6, 0.8]

sft = get_rates(METHODS["SFT"])
points = []
for method, steps in CURVES.items():
    points += [("epochs", method, 0, sft)]
    points += [("epochs", method, step / 184, get_rates([f"{run.rpartition('_')[0]}_{step}" for run in METHODS[method]]))
               for step in steps]
for method, rates in LEARNING_RATES.items():
    points += [("learning_rate", method, rate, get_rates(runs)) for rate, runs in rates.items()]
for method in ("GRPO", "SFT"):
    points += [("temperature", method, temperature, get_rates([f"{run}_T{temperature}" for run in METHODS[method]]))
               for temperature in TEMPERATURES]
    points += [("temperature", method, 1, get_rates(METHODS[method]))]
table = make_table([{"parameter": parameter, "method": method, "x": float(x), **get_interval(values, 2)}
                    for parameter, method, x, values in points])

methods = ["GRPO", "Online RFT", "GRPO on half the training set", "Random reward", "SFT"]
legend = alt.Legend(title=None, orient="bottom", columns=5, labelLimit=0, symbolSize=60, symbolOpacity=1)
panels = []
for parameter, title, x_scale, ticks in [
        ("epochs", "Epochs", alt.Scale(domain=[0, 2]), [0, 0.5, 1, 1.5, 2]),
        ("learning_rate", "Learning rate", alt.Scale(type="log", domain=[2e-7, 2.5e-6], nice=False),
         [2.5e-7, 5e-7, 1e-6, 2e-6]),
        ("temperature", "Temperature", alt.Scale(domain=[0, 1]), [0, 0.2, 0.4, 0.6, 0.8, 1])]:
    is_first = parameter == "epochs"
    base = alt.Chart(table.filter(parameter=parameter)).encode(
        x=alt.X("x:Q", title=title, scale=x_scale,
                axis=alt.Axis(values=ticks, grid=False, format=".1e" if parameter == "learning_rate" else "~g")),
        color=alt.Color("method:N", scale=scale_colors(methods), legend=legend))
    y = alt.Y("mean:Q", title="Pass@1 (%)" if is_first else None, scale=alt.Scale(domain=[0, 35], nice=False),
              axis=alt.Axis(values=[0, 10, 20, 30], labels=is_first))
    panels.append(alt.layer(
        base.mark_area(opacity=0.15).encode(y=y.copy(), y2="high:Q").transform_calculate(mean="datum.low"),
        base.mark_line().encode(y=y, strokeDash=alt.StrokeDash(
            "method:N", scale=alt.Scale(domain=methods, range=[[1, 0], [1, 0], [4, 3], [1, 0], [1, 0]]), legend=legend)),
        base.mark_point(filled=True, size=40, opacity=1).encode(y=y, shape=alt.Shape(
            "method:N", scale=alt.Scale(domain=methods, range=["circle", "triangle-up", "diamond", "cross", "square"]),
            legend=legend))).properties(width=190, height=190))
save_chart(alt.hconcat(*panels), "parameters")
