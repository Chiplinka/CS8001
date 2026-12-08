"""Pass rates, confidence intervals and charts shared by the chart scripts."""

import random
from pathlib import Path
from typing import Any, Self

import altair as alt
import polars as pl
from pydantic import BaseModel


def read_run(path: Path) -> pl.DataFrame:
    """Read whether each output passed: by the full tests where the problem has them, otherwise by its sample tests."""
    official_path = path.with_name(f"{path.stem}.official.jsonl")
    if path.parent.name == "bringup":
        return pl.read_ndjson(official_path).select("task_id", "passed")
    rows = pl.read_ndjson(path, infer_schema_length=None)
    if "sample" not in rows.columns:
        rows = rows.with_columns(sample=pl.lit(0, pl.Int64))
    rows = rows.select("task_id", "sample", "passed")
    if path.parent.name == "humaneval":
        return rows.select("task_id", "passed")
    official = pl.read_ndjson(official_path, infer_schema_length=None)
    source, _, _ = path.parent.name.partition("_")
    problems = pl.read_parquet(f"data/{source}/official_tests.parquet", columns=["problem_id"])["problem_id"]
    expected = rows.filter(pl.col("task_id").str.split("/").list.get(1).is_in(problems.implode()))
    if official.height != expected.height:
        raise ValueError(f"{official_path} is incomplete: delete it and run cs8001-run-tests again")
    joined = rows.join(official, on=["task_id", "sample"], how="left", validate="1:1")
    if joined["official_passed"].count() != official.height or not (joined["passed"] == joined["sample_passed"]).all():
        raise ValueError(f"{official_path} does not match {path}")
    return joined.select("task_id", passed=pl.coalesce("official_passed", "passed"))


def read_runs(pattern: str) -> pl.DataFrame:
    """Read the runs whose files in `results/` match the pattern."""
    paths = sorted(Path("results").glob(f"{pattern}.jsonl"))
    return pl.concat([read_run(path).with_columns(run=pl.lit(path.stem)) for path in paths])


def get_rates(pattern: str) -> pl.Series:
    """Compute each task's pass rate, averaged over the runs."""
    return read_runs(pattern).group_by("task_id").agg(pl.col("passed").mean()).sort("task_id")["passed"]


def get_any_rates(pattern: str) -> pl.Series:
    """Compute the share of runs in which any sample of the task passed."""
    solved = read_runs(pattern).group_by("task_id", "run").agg(pl.col("passed").any())
    return solved.group_by("task_id").agg(pl.col("passed").mean()).sort("task_id")["passed"]


class Interval(BaseModel):
    """A mean over tasks and its 95% confidence interval, in percent."""

    name: str
    mean: float
    low: float
    high: float

    @classmethod
    def from_rates(cls, rates: pl.Series, **labels: Any) -> Self:
        """Compute the interval with a bootstrap over tasks. For a difference of two methods, it is a paired bootstrap."""
        rng = random.Random(0)
        values = rates.to_list()
        count = len(values)
        means = sorted(100 * sum(values[rng.randrange(count)] for _ in range(count)) / count for _ in range(10_000))
        return cls(mean=100 * rates.mean(), low=means[250], high=means[9750], **labels)


def print_table(title: str, rows: list[Interval]) -> pl.DataFrame:
    """Print the rows in full, and return them as a table."""
    table = pl.DataFrame(rows)
    with pl.Config(
        tbl_rows=-1, fmt_str_lengths=50, float_precision=1, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True
    ):
        print(title, table, sep="\n")
    return table


def draw_bars(title: str, rows: list[Interval]) -> alt.LayerChart:
    """Print the rows, and draw them as bars with confidence intervals."""
    base = alt.Chart(print_table(title, rows), height=200).encode(y=alt.Y("name:N", sort=None, title=None))
    bars = base.mark_bar().encode(x=alt.X("mean:Q", title=title), color=alt.Color("name:N", sort=None, legend=None))
    return bars + base.mark_rule(strokeWidth=2).encode(x="low:Q", x2="high:Q")


def save_chart(chart: alt.TopLevelMixin, name: str) -> None:
    """Save a chart as `charts/<name>.pdf`."""
    path = Path("charts", f"{name}.pdf")
    path.parent.mkdir(exist_ok=True)
    chart.configure_axis(labelLimit=0).configure_legend(orient="top", labelLimit=0).save(path)
    print(path)
