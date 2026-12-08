"""Pass rates, confidence intervals and charts shared by the analysis scripts."""

import random
from pathlib import Path

import altair as alt
import polars as pl

ANALYSIS = Path(__file__).resolve().parent
RESULTS = ANALYSIS.parent / "results"
DRAWS = 10_000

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
COLORS = {"SFT": "#00796B", "GRPO": "#257DE0", "DAPO": "#6250D6", "GRPO in verl": "#87B8EE", "Online RFT": "#F47230",
          "GRPO + generated tests": "#00B894", "SFT on RL tasks": "#F2A600", "Random reward": "#EE7FAC", "PPO": "#008A17",
          "GRPO on half the training set": "#257DE0", "GG": "#F47230"}
# BringUp programs with copies in the SFT training data, left out of every BringUp number
BRINGUP_COPIES = ["qsort-demo", "donut", "spirograph", "fft-int", "knights-tour", "mersenne", "c-interp", "fy-shuffle",
                  "max-subseq", "cipher", "graph-tests", "boyer-moore-search"]


def read_passes(run: str, benchmark: str, decoding: str) -> pl.DataFrame:
    """Read whether each output passed: by the full tests where the problem has them, otherwise by its sample tests."""
    path = RESULTS / benchmark / f"{run}_{decoding}.jsonl"
    official_path = path.with_name(f"{path.stem}.official.jsonl")
    if benchmark == "bringup":
        return pl.read_ndjson(official_path).filter(~pl.col("task_id").is_in(BRINGUP_COPIES))
    rows = pl.read_ndjson(path, infer_schema_length=None)
    rows = rows.select("task_id", "passed", sample=pl.col("sample") if "sample" in rows.columns else pl.lit(0, pl.Int64))
    if benchmark == "humaneval":
        return rows
    official = pl.read_ndjson(official_path, infer_schema_length=None)
    problems = pl.concat([pl.read_parquet(ANALYSIS.parent / f"data/{source}/official_tests.parquet", columns=["problem_id"])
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
    means = sorted(sum(values[rng.randrange(count)] for _ in range(count)) / count for _ in range(DRAWS))
    interval = {"mean": sum(values) / count, "low": means[int(0.025 * DRAWS)], "high": means[int(0.975 * DRAWS)]}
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


def scale_colors(methods: list[str]) -> alt.Scale:
    """Give each method its color."""
    return alt.Scale(domain=methods, range=[COLORS[method] for method in methods])


def draw_intervals(table: pl.DataFrame, rows: str, color: alt.Color, title: str, domain: list[float], prefix: str = "",
                   row_labels: bool = True) -> alt.LayerChart:
    """Draw bars with confidence intervals."""
    mean, low, high = f"{prefix}mean", f"{prefix}low", f"{prefix}high"
    base = alt.Chart(table.drop_nulls(mean)).encode(
        y=alt.Y(f"{rows}:N", sort=None, title=None, scale=alt.Scale(domain=table[rows].to_list()),
                axis=alt.Axis(ticks=False, labels=row_labels)))
    x = alt.X(f"{mean}:Q", title=title, scale=alt.Scale(domain=domain, nice=False))
    positive = alt.datum[mean] >= 0
    label = alt.Text(f"{mean}:Q", format=".1f")
    return alt.layer(
        base.mark_bar(size=10).encode(x=x, color=color),
        base.mark_errorbar(ticks={"size": 5}, color="black").encode(x=alt.X(f"{low}:Q", title=title), x2=f"{high}:Q"),
        base.transform_filter(positive).mark_text(align="left", dx=4, fontSize=9).encode(x=f"{high}:Q", text=label),
        base.transform_filter(~positive).mark_text(align="right", dx=-4, fontSize=9).encode(x=f"{low}:Q", text=label),
        alt.Chart(pl.DataFrame({"zero": [0]})).mark_rule(color="black").encode(x="zero:Q"))


def draw_groups(table: pl.DataFrame, rows: str, group: str, color: alt.Color, title: str, domain: list[float],
                row_labels: bool = True, **encodings: alt.Opacity) -> alt.LayerChart:
    """Draw grouped bars with their values."""
    base = alt.Chart(table).encode(
        x=alt.X("value:Q", title=title, scale=alt.Scale(domain=domain, nice=False)),
        y=alt.Y(f"{rows}:N", sort=None, title=None, scale=alt.Scale(domain=table[rows].unique(maintain_order=True).to_list()),
                axis=alt.Axis(ticks=False, labels=row_labels)),
        yOffset=alt.YOffset(f"{group}:N", sort=None, scale=alt.Scale(domain=table[group].unique(maintain_order=True).to_list())))
    return base.mark_bar().encode(color=color, **encodings) + base.mark_text(align="left", dx=3, fontSize=8).encode(
        text=alt.Text("value:Q", format=".1f"))


def save_chart(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a chart as a PDF next to the scripts."""
    chart.configure_axis(labelLimit=0).configure_view(stroke=None).save(ANALYSIS / f"{name}.pdf")
    print(ANALYSIS / f"{name}.pdf")
