"""Compare GRPO with online RFT at each way of decoding."""

import altair as alt

from common import METHODS, draw_intervals, get_interval, get_rates, make_table, save_chart, subtract


def compare(suffix: str = "", decoding: str = "sample16") -> dict[str, float]:
    """Compute GRPO's pass rate minus online RFT's, with its confidence interval."""
    grpo, rft = [get_rates([f"{run}{suffix}" for run in METHODS[method]], decoding=decoding)
                 for method in ("GRPO", "Online RFT")]
    return get_interval(subtract(grpo, rft))


table = make_table([{"decoding": "T = 1", **compare()}, {"decoding": "T = 0.2", **compare("_T0.2")},
                    {"decoding": "Greedy", **compare("_T0")}, {"decoding": "Beam-8", **compare(decoding="beam8")}])
shades = alt.Scale(domain=table["decoding"].to_list(), range=["#257DE0", "#71AAEB", "#B3D2F4", "#164B86"])
chart = draw_intervals(table, "decoding", alt.Color("decoding:N", scale=shades, legend=None),
                       "GRPO minus online RFT (points)", [-2, 8]).properties(width=300, height=110)
save_chart(chart, "gap")
