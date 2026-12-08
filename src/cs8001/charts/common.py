"""Pass rates, confidence intervals and charts shared by the chart scripts."""

import random
from pathlib import Path

import altair as alt
import polars as pl

METHODS = {
    "SFT": ["sft_seed0"],
    "GRPO": ["grpo_seed0_368", "grpo_seed1_368"],
    "DAPO": ["verl_dapo_seed0_368", "verl_dapo_seed1_368"],
    "GRPO in verl": ["verl_grpo_seed0_368"],
    "Online RFT": ["online_rft_seed0_368", "online_rft_seed1_368"],
    "GRPO + generated tests": ["generated_tests_seed0_368", "generated_tests_seed1_368"],
    "SFT on RL tasks": ["sft_on_rl_tasks_seed0", "sft_on_rl_tasks_seed1"],
    "Random reward": ["random_reward_seed0_368"],
    "PPO": ["verl_ppo_seed0_460"],
    "GRPO on half the training set": ["half_training_set_seed0_184", "half_training_set_seed1_184"],
}
BEAM8 = {"SFT": METHODS["SFT"], "GRPO": METHODS["GRPO"], "DAPO": ["verl_dapo_seed0_368"],
         "Online RFT": METHODS["Online RFT"]}


def read_passes(run: str, benchmark: str, decoding: str) -> pl.DataFrame:
    """Read whether each output passed: by the full tests where the problem has them, otherwise by its sample tests."""
    path = Path("results", benchmark, f"{run}_{decoding}.jsonl")
    official_path = path.with_name(f"{path.stem}.official.jsonl")
    if benchmark == "bringup":
        return pl.read_ndjson(official_path)
    rows = pl.read_ndjson(path, infer_schema_length=None)
    rows = rows.select("task_id", "passed", sample=pl.col("sample") if "sample" in rows.columns else pl.lit(0, pl.Int64))
    if benchmark == "humaneval":
        return rows
    official = pl.read_ndjson(official_path, infer_schema_length=None)
    problems = pl.concat([pl.read_parquet(f"data/{source}/official_tests.parquet", columns=["problem_id"])
                          for source in ("codenet", "codeforces")])
    has_tests = pl.col("task_id").str.split("/").list.get(1).is_in(problems["problem_id"].implode())
    if official.height != rows.filter(has_tests).height:
        raise ValueError(f"{official_path} is incomplete: delete it and run cs8001-run-tests again")
    joined = rows.join(official, on=["task_id", "sample"], how="left", validate="1:1")
    if joined["official_passed"].count() != official.height or not (joined["passed"] == joined["sample_passed"]).all():
        raise ValueError(f"{official_path} does not match {path}")
    return joined.with_columns(passed=pl.coalesce("official_passed", "passed"))


def get_rates(runs: list[str], benchmark: str = "codenet_val", decoding: str = "sample16",
              any_sample: bool = False) -> list[float]:
    """Compute each task's pass rate, averaged over the runs. With `any_sample`, a task passes if any sample does."""
    score = pl.col("passed").any().cast(pl.Float64) if any_sample else pl.col("passed").mean()
    tables = [read_passes(run, benchmark, decoding).group_by("task_id").agg(score=score).sort("task_id") for run in runs]
    if any(not table["task_id"].equals(tables[0]["task_id"]) for table in tables):
        raise ValueError(f"{runs} have different tasks")
    return [sum(scores) / len(runs) for scores in zip(*[table["score"] for table in tables])]


def subtract(values: list[float], base: list[float]) -> list[float]:
    """Subtract two methods task by task."""
    return [value - other for value, other in zip(values, base, strict=True)]


def get_interval(values: list[float], digits: int = 1) -> dict[str, float]:
    """Compute the mean over tasks and its 95% bootstrap confidence interval, in percent."""
    rng, count = random.Random(0), len(values)
    # Resample the tasks with replacement. With paired differences, this is a paired bootstrap
    means = sorted(sum(values[rng.randrange(count)] for _ in range(count)) / count for _ in range(10_000))
    interval = {"mean": sum(values) / count, "low": means[250], "high": means[9750]}
    return {key: round(100 * value, digits) for key, value in interval.items()}


def get_percent(values: list[float]) -> float:
    """Compute the mean over tasks in percent."""
    return round(100 * sum(values) / len(values), 1)


def make_table(rows: list[dict]) -> pl.DataFrame:
    """Make a table and print it in full."""
    table = pl.DataFrame(rows, infer_schema_length=None)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=50, tbl_hide_dataframe_shape=True):
        print(table)
    return table


def draw_intervals(table: pl.DataFrame, rows: str, title: str, prefix: str = "") -> alt.LayerChart:
    """Draw bars with confidence intervals."""
    base = alt.Chart(table, height=200).encode(y=alt.Y(f"{rows}:N", sort=None, title=None))
    return base.mark_bar().encode(x=alt.X(f"{prefix}mean:Q", title=title)) + base.mark_rule(strokeWidth=2).encode(
        x=f"{prefix}low:Q", x2=f"{prefix}high:Q")


def draw_groups(table: pl.DataFrame, rows: str, groups: list[str]) -> alt.Chart:
    """Draw one bar per group in each row."""
    return alt.Chart(table.unpivot(groups, index=rows, variable_name="group"), height=200).mark_bar().encode(
        x=alt.X("value:Q", title="Accuracy (%)"), y=alt.Y(f"{rows}:N", sort=None, title=None),
        yOffset=alt.YOffset("group:N", sort=None), color=alt.Color("group:N", sort=None, title=None))


def save_chart(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a chart as `charts/<name>.pdf`."""
    path = Path("charts", f"{name}.pdf")
    path.parent.mkdir(exist_ok=True)
    # The Okabe-Ito colors, which colorblind readers can tell apart
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    chart.configure_range(category=colors).configure_mark(color=colors[0]).configure_axis(labelLimit=0).configure_legend(
        orient="top", labelLimit=0).save(path)
    print(path)
