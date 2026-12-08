"""Compare GRPO with online RFT at each way of decoding."""

from cs8001.charts.common import METHODS, draw_intervals, get_interval, get_rates, make_table, save_chart, subtract


def compare(suffix: str = "", decoding: str = "sample16") -> dict[str, float]:
    """Compute GRPO's pass rate minus online RFT's, with its confidence interval."""
    grpo, rft = [get_rates([f"{run}{suffix}" for run in METHODS[method]], decoding=decoding)
                 for method in ("GRPO", "Online RFT")]
    return get_interval(subtract(grpo, rft))


def main() -> None:
    """Print the table and draw the chart."""
    table = make_table([{"decoding": "T = 1", **compare()}, {"decoding": "T = 0.2", **compare("_T0.2")},
                        {"decoding": "Greedy", **compare("_T0")}, {"decoding": "Beam-8", **compare(decoding="beam8")}])
    save_chart(draw_intervals(table, "decoding", "GRPO minus online RFT (points)"), "gap")


if __name__ == "__main__":
    main()
