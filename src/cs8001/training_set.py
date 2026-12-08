"""Build the RL training set from the tasks that the SFT model sometimes solves."""

import json
from pathlib import Path

import polars as pl

from cs8001.evaluate import sample


def write_fp16_model() -> None:
    """Make a copy of the SFT model that loads in fp16. Its files are links, except the config."""
    model, fp16_model = Path("runs/sft_seed0"), Path("runs/sft_fp16")
    settings = json.loads(model.joinpath("config.json").read_text())
    fp16_model.mkdir(parents=True, exist_ok=True)
    for path in model.iterdir():
        link = fp16_model / path.name
        if path.is_file() and path.name != "config.json" and not link.exists():
            link.symlink_to(path.resolve())
    key = "torch_dtype" if "torch_dtype" in settings else "dtype"
    settings[key] = "float16"
    fp16_model.joinpath("config.json").write_text(json.dumps(settings, indent=2))


def filter_tasks() -> None:
    """Keep the tasks with both passing and failing samples, and write the files for TRL and verl."""
    size = 2944
    samples = pl.read_ndjson("runs/sft_samples.jsonl", infer_schema_length=None)
    passes = samples.group_by("task_id", "rank").agg(pass_rate=pl.col("passed").mean())
    # If all samples of a task get the same reward, GRPO's advantages are 0 and the task teaches nothing
    mixed = passes.filter(pl.col("pass_rate").is_between(0, 1, closed="none")).sort("rank").head(size)
    if mixed.height < size:
        raise ValueError(f"only {mixed.height} tasks both pass and fail: the training set needs {size}")
    tasks = mixed.select("task_id").join(pl.read_ndjson("data/rl/train.jsonl"), on="task_id", validate="1:1", maintain_order="left")
    problem = pl.col("task_id").str.split("/").list.slice(0, 2).list.join("/")
    problems = tasks.group_by(problem=problem).len().sort("problem").sample(fraction=1.0, shuffle=True, seed=0)
    # Choose whole problems, so that the two halves share none
    half = problems.filter(pl.col("len").cum_sum() <= size // 2)["problem"]
    tasks.filter(problem.is_in(half.implode())).write_ndjson("data/rl/training_set_half.jsonl")
    tasks.select(data_source=pl.lit("cs8001"), prompt="prompt",
                 reward_model=pl.struct(style=pl.lit("rule"), ground_truth="task_id"),
                 extra_info=pl.struct("task_id")).write_parquet("data/rl/training_set_verl.parquet")
    tasks.write_ndjson("data/rl/training_set.jsonl")


def main() -> None:
    """Sample 16 outputs per task from the SFT model, and choose the tasks."""
    if Path("data/rl/training_set.jsonl").exists():
        raise SystemExit("data/rl/training_set.jsonl exists")
    write_fp16_model()
    sample("runs/sft_fp16", Path("data/rl/train.jsonl"), Path("runs/sft_samples.jsonl"), dtype="float16")
    filter_tasks()
