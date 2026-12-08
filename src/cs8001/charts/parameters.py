"""Plot the learning curves, the learning rates and the sampling temperatures."""

import altair as alt

from cs8001.charts.common import Interval, get_rates, print_table, save_chart


class Point(Interval):
    """A method's pass rate at one value of a parameter."""

    value: float


def draw_curves(title: str, points: list[Point], axis: alt.X) -> alt.LayerChart:
    """Print the points, and draw one line per method with its confidence intervals."""
    base = alt.Chart(print_table(title, points)).encode(x=axis.title(title), color=alt.Color("name:N", sort=None, title=None))
    band = base.mark_area(opacity=0.2).encode(y=alt.Y("low:Q", title="Pass@1 (%)"), y2="high:Q")
    return band + base.mark_line(point=True).encode(y="mean:Q")


def main() -> None:
    """Print the tables and draw the chart."""
    sft = get_rates("codenet_val/sft_seed0_sample16")
    grpo = get_rates("codenet_val/grpo_seed*_368_sample16")
    online_rft = get_rates("codenet_val/online_rft_seed*_368_sample16")
    epochs = draw_curves(
        "Epochs",
        [
            Point.from_rates(sft, name="GRPO", value=0),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_92_sample16"), name="GRPO", value=0.5),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_184_sample16"), name="GRPO", value=1),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_276_sample16"), name="GRPO", value=1.5),
            Point.from_rates(grpo, name="GRPO", value=2),
            Point.from_rates(sft, name="Online RFT", value=0),
            Point.from_rates(get_rates("codenet_val/online_rft_seed*_184_sample16"), name="Online RFT", value=1),
            Point.from_rates(online_rft, name="Online RFT", value=2),
            Point.from_rates(sft, name="GRPO on half the training set", value=0),
            Point.from_rates(
                get_rates("codenet_val/half_training_set_seed*_92_sample16"), name="GRPO on half the training set", value=0.5
            ),
            Point.from_rates(
                get_rates("codenet_val/half_training_set_seed*_184_sample16"), name="GRPO on half the training set", value=1
            ),
            Point.from_rates(sft, name="Random reward", value=0),
            Point.from_rates(get_rates("codenet_val/random_reward_seed*_184_sample16"), name="Random reward", value=1),
            Point.from_rates(get_rates("codenet_val/random_reward_seed*_276_sample16"), name="Random reward", value=1.5),
            Point.from_rates(get_rates("codenet_val/random_reward_seed*_368_sample16"), name="Random reward", value=2),
        ],
        alt.X("value:Q"),
    )
    learning_rates = draw_curves(
        "Learning rate (1e-7)",
        [
            Point.from_rates(get_rates("codenet_val/grpo_lr5e-7_seed*_368_sample16"), name="GRPO", value=5),
            Point.from_rates(grpo, name="GRPO", value=10),
            Point.from_rates(get_rates("codenet_val/grpo_lr2e-6_seed*_368_sample16"), name="GRPO", value=20),
            Point.from_rates(get_rates("codenet_val/online_rft_lr2.5e-7_seed*_368_sample16"), name="Online RFT", value=2.5),
            Point.from_rates(get_rates("codenet_val/online_rft_lr5e-7_seed*_368_sample16"), name="Online RFT", value=5),
            Point.from_rates(online_rft, name="Online RFT", value=10),
            Point.from_rates(get_rates("codenet_val/online_rft_lr2e-6_seed*_368_sample16"), name="Online RFT", value=20),
        ],
        alt.X("value:Q").scale(type="log", base=2, nice=False),
    )
    temperatures = draw_curves(
        "Temperature",
        [
            Point.from_rates(get_rates("codenet_val/grpo_seed*_368_T0_sample16"), name="GRPO", value=0),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_368_T0.2_sample16"), name="GRPO", value=0.2),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_368_T0.4_sample16"), name="GRPO", value=0.4),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_368_T0.6_sample16"), name="GRPO", value=0.6),
            Point.from_rates(get_rates("codenet_val/grpo_seed*_368_T0.8_sample16"), name="GRPO", value=0.8),
            Point.from_rates(grpo, name="GRPO", value=1),
            Point.from_rates(get_rates("codenet_val/sft_seed0_T0_sample16"), name="SFT", value=0),
            Point.from_rates(get_rates("codenet_val/sft_seed0_T0.2_sample16"), name="SFT", value=0.2),
            Point.from_rates(get_rates("codenet_val/sft_seed0_T0.4_sample16"), name="SFT", value=0.4),
            Point.from_rates(get_rates("codenet_val/sft_seed0_T0.6_sample16"), name="SFT", value=0.6),
            Point.from_rates(get_rates("codenet_val/sft_seed0_T0.8_sample16"), name="SFT", value=0.8),
            Point.from_rates(sft, name="SFT", value=1),
        ],
        alt.X("value:Q"),
    )
    save_chart(alt.hconcat(epochs, learning_rates, temperatures).resolve_scale(y="shared"), "parameters")


if __name__ == "__main__":
    main()
