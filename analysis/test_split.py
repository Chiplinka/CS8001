"""Compare DAPO with SFT and GG on the test problems, HumanEval-C and BringUp."""

import altair as alt

from common import (COLORS, METHODS, draw_groups, draw_intervals, get_interval, get_percent, get_rates, make_table, save_chart,
                    scale_colors, subtract)

TEST_ROWS = [("CodeNet test pass@1 (verdict)", "codenet_test", "sample16"),
             ("CodeNet test beam-8 accuracy", "codenet_test", "beam8"),
             ("HumanEval-C beam-8 accuracy", "humaneval", "beam8"), ("BringUp beam-8 accuracy (54 clean)", "bringup", "beam8")]

method = "DAPO"  # chosen on validation
rows = []
for label, benchmark, decoding in TEST_ROWS:
    sft, values = [get_rates(METHODS[name], benchmark, decoding) for name in ("SFT", method)]
    gg = get_percent(get_rates(["gg"], benchmark, decoding))
    rows.append({"benchmark": label, "GG": gg, "SFT": get_percent(sft), method: get_percent(values),
                 **get_interval(subtract(values, sft))})
table = make_table(rows)

models = ["GG", "SFT", method]
accuracy = table.select("benchmark", *models).unpivot(index="benchmark", variable_name="model")
color = alt.Color("model:N", scale=scale_colors(models), legend=alt.Legend(title=None, orient="top"))
low, high = min(0, table["low"].min()) - 6, max(0, table["high"].max()) + 6
chart = alt.hconcat(
    draw_groups(accuracy, "benchmark", "model", color, "Accuracy (%)", [0, accuracy["value"].max() + 8]
                ).properties(width=240, height=160),
    draw_intervals(table, "benchmark", alt.value(COLORS[method]), "Gain over SFT (points)", [low, high], row_labels=False
                   ).properties(width=240, height=160))
save_chart(chart, "test_split")
