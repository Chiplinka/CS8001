"""Compare DAPO with SFT and GG on the test problems, HumanEval-C and BringUp."""

from cs8001.charts.common import (METHODS, draw_groups, draw_intervals, get_interval, get_percent, get_rates, make_table,
                                  save_chart, subtract)


def main() -> None:
    """Print the table and draw the chart."""
    rows = []
    for label, benchmark, decoding in [("CodeNet test pass@1 (verdict)", "codenet_test", "sample16"),
                                       ("CodeNet test beam-8 accuracy", "codenet_test", "beam8"),
                                       ("HumanEval-C beam-8 accuracy", "humaneval", "beam8"),
                                       ("BringUp beam-8 accuracy", "bringup", "beam8")]:
        # DAPO was chosen on validation
        gg, sft, dapo = [get_rates(runs, benchmark, decoding) for runs in (["gg"], METHODS["SFT"], METHODS["DAPO"])]
        rows.append({"benchmark": label, "GG": get_percent(gg), "SFT": get_percent(sft), "DAPO": get_percent(dapo),
                     **get_interval(subtract(dapo, sft))})
    table = make_table(rows)
    save_chart(draw_groups(table, "benchmark", ["GG", "SFT", "DAPO"])
               | draw_intervals(table, "benchmark", "DAPO's gain over SFT (points)"), "test_split")


if __name__ == "__main__":
    main()
