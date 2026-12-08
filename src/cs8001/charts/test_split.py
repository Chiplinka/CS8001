"""Compare DAPO with SFT and GG on the test problems, HumanEval-C and BringUp."""

from cs8001.charts.common import Interval, draw_bars, get_rates, save_chart


def main() -> None:
    """Print the tables and draw the chart."""
    sampled_sft = get_rates("codenet_test/sft_seed0_sample16")
    sampled_dapo = get_rates("codenet_test/verl_dapo_seed*_368_sample16")
    sampled = draw_bars(
        "CodeNet pass@1 (%)",
        [
            Interval.from_rates(get_rates("codenet_test/gg_sample16"), name="GG"),
            Interval.from_rates(sampled_sft, name="SFT"),
            Interval.from_rates(sampled_dapo, name="DAPO"),
        ],
    )
    beam_sft = get_rates("codenet_test/sft_seed0_beam8")
    beam_dapo = get_rates("codenet_test/verl_dapo_seed*_368_beam8")
    beam = draw_bars(
        "CodeNet beam-8 (%)",
        [
            Interval.from_rates(get_rates("codenet_test/gg_beam8"), name="GG"),
            Interval.from_rates(beam_sft, name="SFT"),
            Interval.from_rates(beam_dapo, name="DAPO"),
        ],
    )
    humaneval_sft = get_rates("humaneval/sft_seed0_beam8")
    humaneval_dapo = get_rates("humaneval/verl_dapo_seed*_368_beam8")
    humaneval = draw_bars(
        "HumanEval-C beam-8 (%)",
        [
            Interval.from_rates(get_rates("humaneval/gg_beam8"), name="GG"),
            Interval.from_rates(humaneval_sft, name="SFT"),
            Interval.from_rates(humaneval_dapo, name="DAPO"),
        ],
    )
    bringup_sft = get_rates("bringup/sft_seed0_beam8")
    bringup_dapo = get_rates("bringup/verl_dapo_seed*_368_beam8")
    bringup = draw_bars(
        "BringUp beam-8 (%)",
        [
            Interval.from_rates(get_rates("bringup/gg_beam8"), name="GG"),
            Interval.from_rates(bringup_sft, name="SFT"),
            Interval.from_rates(bringup_dapo, name="DAPO"),
        ],
    )
    gain = draw_bars(
        "DAPO's gain over SFT (points)",
        [
            Interval.from_rates(sampled_dapo - sampled_sft, name="CodeNet pass@1"),
            Interval.from_rates(beam_dapo - beam_sft, name="CodeNet beam-8"),
            Interval.from_rates(humaneval_dapo - humaneval_sft, name="HumanEval-C beam-8"),
            Interval.from_rates(bringup_dapo - bringup_sft, name="BringUp beam-8"),
        ],
    )
    save_chart((sampled | beam) & (humaneval | bringup) & gain, "test_split")


if __name__ == "__main__":
    main()
