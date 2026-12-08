"""Compare GRPO with online RFT at each way of decoding."""

from cs8001.charts.common import Interval, draw_bars, get_rates, save_chart


def main() -> None:
    """Print the table and draw the chart."""
    sampled = get_rates("codenet_val/grpo_seed*_368_sample16") - get_rates("codenet_val/online_rft_seed*_368_sample16")
    cold = get_rates("codenet_val/grpo_seed*_368_T0.2_sample16") - get_rates("codenet_val/online_rft_seed*_368_T0.2_sample16")
    greedy = get_rates("codenet_val/grpo_seed*_368_T0_sample16") - get_rates("codenet_val/online_rft_seed*_368_T0_sample16")
    beam = get_rates("codenet_val/grpo_seed*_368_beam8") - get_rates("codenet_val/online_rft_seed*_368_beam8")
    save_chart(
        draw_bars(
            "GRPO minus online RFT (points)",
            [
                Interval.from_rates(sampled, name="T = 1"),
                Interval.from_rates(cold, name="T = 0.2"),
                Interval.from_rates(greedy, name="Greedy"),
                Interval.from_rates(beam, name="Beam-8"),
            ],
        ),
        "gap",
    )


if __name__ == "__main__":
    main()
