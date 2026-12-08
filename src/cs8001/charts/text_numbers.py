"""Compute the numbers quoted in the report's text."""

from cs8001.charts.common import METHODS, get_interval, get_rates, make_table, subtract


def main() -> None:
    """Print each number with its confidence interval."""
    grpo, dapo, verl_grpo = [get_rates(METHODS[method]) for method in ("GRPO", "DAPO", "GRPO in verl")]
    beam8 = {method: get_rates(METHODS[method], decoding="beam8") for method in ("SFT", "GRPO", "DAPO", "Online RFT")}
    codeforces = {name: get_rates(runs, "codeforces_val", "beam8")
                  for name, runs in {"SFT": METHODS["SFT"], "GRPO": METHODS["GRPO"], "GG": ["gg"]}.items()}
    make_table([{"number": name, **get_interval(values)} for name, values in {
        "GRPO minus GRPO in verl": subtract(grpo, verl_grpo),
        "DAPO minus GRPO in verl": subtract(dapo, verl_grpo),
        "DAPO minus GRPO": subtract(dapo, grpo),
        "GG, beam-8": get_rates(["gg"], decoding="beam8"),
        **{f"{method}, beam-8": values for method, values in beam8.items()},
        **{f"{method} minus SFT, beam-8": subtract(beam8[method], beam8["SFT"]) for method in ("GRPO", "Online RFT")},
        "DAPO minus GRPO, beam-8": subtract(beam8["DAPO"], beam8["GRPO"]),
        **{f"{name}, Codeforces beam-8": values for name, values in codeforces.items()},
        "GRPO minus SFT, Codeforces beam-8": subtract(codeforces["GRPO"], codeforces["SFT"]),
    }.items()])


if __name__ == "__main__":
    main()
