"""Compare every method with SFT on the validation problems."""

import polars as pl

from cs8001.charts.common import Interval, draw_bars, get_any_rates, get_rates, read_runs, save_chart


def main() -> None:
    """Print the tables and draw the chart."""
    sft = get_rates("codenet_val/sft_seed0_sample16")
    grpo = get_rates("codenet_val/grpo_seed*_368_sample16")
    dapo = get_rates("codenet_val/verl_dapo_seed*_368_sample16")
    verl_grpo = get_rates("codenet_val/verl_grpo_seed*_368_sample16")
    online_rft = get_rates("codenet_val/online_rft_seed*_368_sample16")
    generated_tests = get_rates("codenet_val/generated_tests_seed*_368_sample16")
    half_training_set = get_rates("codenet_val/half_training_set_seed*_184_sample16")
    sft_on_rl_tasks = get_rates("codenet_val/sft_on_rl_tasks_seed*_sample16")
    random_reward = get_rates("codenet_val/random_reward_seed*_368_sample16")
    ppo = get_rates("codenet_val/verl_ppo_seed*_460_sample16")
    pass_at_1 = draw_bars(
        "Pass@1 (%)",
        [
            Interval.from_rates(sft, name="SFT"),
            Interval.from_rates(grpo, name="GRPO"),
            Interval.from_rates(dapo, name="DAPO"),
            Interval.from_rates(verl_grpo, name="GRPO in verl"),
            Interval.from_rates(online_rft, name="Online RFT"),
            Interval.from_rates(generated_tests, name="GRPO + generated tests"),
            Interval.from_rates(half_training_set, name="GRPO on half the training set"),
            Interval.from_rates(sft_on_rl_tasks, name="SFT on RL tasks"),
            Interval.from_rates(random_reward, name="Random reward"),
            Interval.from_rates(ppo, name="PPO"),
        ],
    )
    gain = draw_bars(
        "Gain over SFT (points)",
        [
            Interval.from_rates(grpo - sft, name="GRPO"),
            Interval.from_rates(dapo - sft, name="DAPO"),
            Interval.from_rates(verl_grpo - sft, name="GRPO in verl"),
            Interval.from_rates(online_rft - sft, name="Online RFT"),
            Interval.from_rates(generated_tests - sft, name="GRPO + generated tests"),
            Interval.from_rates(half_training_set - sft, name="GRPO on half the training set"),
            Interval.from_rates(sft_on_rl_tasks - sft, name="SFT on RL tasks"),
            Interval.from_rates(random_reward - sft, name="Random reward"),
            Interval.from_rates(ppo - sft, name="PPO"),
        ],
    )
    beam_8 = draw_bars(
        "Beam-8 accuracy (%)",
        [
            Interval.from_rates(get_rates("codenet_val/sft_seed0_beam8"), name="SFT"),
            Interval.from_rates(get_rates("codenet_val/grpo_seed*_368_beam8"), name="GRPO"),
            Interval.from_rates(get_rates("codenet_val/verl_dapo_seed*_368_beam8"), name="DAPO"),
            Interval.from_rates(get_rates("codenet_val/online_rft_seed*_368_beam8"), name="Online RFT"),
        ],
    )
    pass_at_16 = draw_bars(
        "Pass@16 (%)",
        [
            Interval.from_rates(get_any_rates("codenet_val/sft_seed0_sample16"), name="SFT"),
            Interval.from_rates(get_any_rates("codenet_val/grpo_seed*_368_sample16"), name="GRPO"),
            Interval.from_rates(get_any_rates("codenet_val/verl_dapo_seed*_368_sample16"), name="DAPO"),
            Interval.from_rates(get_any_rates("codenet_val/verl_grpo_seed*_368_sample16"), name="GRPO in verl"),
            Interval.from_rates(get_any_rates("codenet_val/online_rft_seed*_368_sample16"), name="Online RFT"),
            Interval.from_rates(get_any_rates("codenet_val/generated_tests_seed*_368_sample16"), name="GRPO + generated tests"),
            Interval.from_rates(
                get_any_rates("codenet_val/half_training_set_seed*_184_sample16"), name="GRPO on half the training set"
            ),
            Interval.from_rates(get_any_rates("codenet_val/sft_on_rl_tasks_seed*_sample16"), name="SFT on RL tasks"),
            Interval.from_rates(get_any_rates("codenet_val/random_reward_seed*_368_sample16"), name="Random reward"),
            Interval.from_rates(get_any_rates("codenet_val/verl_ppo_seed*_460_sample16"), name="PPO"),
        ],
    )
    runs = read_runs("codenet_val/*_sample16").group_by("run").agg(pass_at_1=100 * pl.col("passed").mean()).sort("run")
    with pl.Config(tbl_rows=-1, fmt_str_lengths=50, float_precision=1):
        print("Pass@1 of each run (%)", runs, sep="\n")
    save_chart((pass_at_1 | gain) & (beam_8 | pass_at_16), "results")


if __name__ == "__main__":
    main()
