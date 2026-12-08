"""Compute the numbers quoted in the report's text."""

from cs8001.charts.common import Interval, get_rates, print_table


def main() -> None:
    """Print each number with its confidence interval."""
    grpo = get_rates("codenet_val/grpo_seed*_368_sample16")
    dapo = get_rates("codenet_val/verl_dapo_seed*_368_sample16")
    verl_grpo = get_rates("codenet_val/verl_grpo_seed*_368_sample16")
    print_table(
        "Pass@1 (points)",
        [
            Interval.from_rates(grpo - verl_grpo, name="GRPO minus GRPO in verl"),
            Interval.from_rates(dapo - verl_grpo, name="DAPO minus GRPO in verl"),
            Interval.from_rates(dapo - grpo, name="DAPO minus GRPO"),
        ],
    )
    sft_beam = get_rates("codenet_val/sft_seed0_beam8")
    grpo_beam = get_rates("codenet_val/grpo_seed*_368_beam8")
    dapo_beam = get_rates("codenet_val/verl_dapo_seed*_368_beam8")
    online_rft_beam = get_rates("codenet_val/online_rft_seed*_368_beam8")
    print_table(
        "Beam-8 accuracy (%)",
        [
            Interval.from_rates(get_rates("codenet_val/gg_beam8"), name="GG"),
            Interval.from_rates(grpo_beam - sft_beam, name="GRPO minus SFT"),
            Interval.from_rates(online_rft_beam - sft_beam, name="Online RFT minus SFT"),
            Interval.from_rates(dapo_beam - grpo_beam, name="DAPO minus GRPO"),
        ],
    )
    sft_codeforces = get_rates("codeforces_val/sft_seed0_beam8")
    grpo_codeforces = get_rates("codeforces_val/grpo_seed*_368_beam8")
    print_table(
        "Codeforces beam-8 accuracy (%)",
        [
            Interval.from_rates(sft_codeforces, name="SFT"),
            Interval.from_rates(grpo_codeforces, name="GRPO"),
            Interval.from_rates(get_rates("codeforces_val/gg_beam8"), name="GG"),
            Interval.from_rates(grpo_codeforces - sft_codeforces, name="GRPO minus SFT"),
        ],
    )


if __name__ == "__main__":
    main()
