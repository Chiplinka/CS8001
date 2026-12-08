"""HTTP server that runs the tests on model outputs. Its verdicts are the reward in training."""

import json
import time
from collections import Counter
from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import polars as pl
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cs8001.harness import Result, check, check_stdio


def read_tasks() -> pl.DataFrame:
    """Read every task with its tests: a C test driver, or inputs with their expected outputs."""
    paths = ["data/mbpp/train.jsonl", "data/mbpp/dev.jsonl", "data/benchmarks/humaneval.jsonl", "data/codenet/train.jsonl",
             "data/codenet/val.jsonl", "data/codenet/test.jsonl", "data/codeforces/val.jsonl"]
    schema = {"task_id": pl.String, "driver": pl.String,
              "tests": pl.List(pl.Struct({"input": pl.String, "output": pl.String}))}
    tasks = pl.concat([pl.read_ndjson(path, schema=schema) for path in paths])
    if duplicates := tasks.filter(pl.col("task_id").is_duplicated())["task_id"].unique().to_list():
        raise ValueError(f"task ids in more than one task file: {duplicates}")
    if graderless := tasks.filter(pl.col("driver").is_null() == pl.col("tests").is_null())["task_id"].to_list():
        raise ValueError(f"tasks need exactly one of driver and tests: {graderless}")
    generated = pl.DataFrame(schema={"task_id": pl.String, "tests": pl.String})
    index = Path("data/codenet/generated_tests/index.jsonl")
    if index.exists():
        generated = pl.read_ndjson(index, schema=generated.schema)
    return tasks.join(generated.rename({"tests": "extra_tests"}), on="task_id", how="left")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the tasks and start the scoring processes when the server starts."""
    app.state.tasks = read_tasks()
    with ProcessPoolExecutor(8) as app.state.pool:
        yield


app = FastAPI(lifespan=lifespan)


class Item(BaseModel):
    """One model output to score."""

    task_id: str
    completion: str
    generated_tests: bool = False


def check_item(asm: str, driver: str | None, tests: list[dict[str, str]] | None, extra_tests: str | None) -> Result:
    """Run a task's own tests and, if they pass, the generated tests when asked for."""
    result = check(asm, driver) if driver is not None else check_stdio(asm, tests)
    if not result.passed or extra_tests is None:
        return result
    extra = check_stdio(asm, [json.loads(line) for line in Path(extra_tests).read_text().splitlines()])
    return extra.model_copy(update={"tests": result.tests})


@app.post("/score")
def score(items: list[Item]) -> list[Result]:
    """Score a batch of model outputs, in the same order."""
    start = time.monotonic()
    batch = (
        pl.DataFrame([item.model_dump() for item in items],
                     schema={"task_id": pl.String, "completion": pl.String, "generated_tests": pl.Boolean})
        .join(app.state.tasks, on="task_id", how="left", maintain_order="left")
        # The answer is the last ```armasm block, or the whole text if there is none
        .with_columns(asm=pl.col("completion").str.extract(r"(?s)(?:.*```armasm\n)?(.*?)(?:```|$)", 1))
    )
    if unknown := batch.filter(pl.col("driver").is_null() & pl.col("tests").is_null())["task_id"].to_list():
        raise HTTPException(404, f"unknown task ids: {unknown}")
    extra_tests = batch.select(pl.when("generated_tests").then("extra_tests"))["extra_tests"]
    results = list(app.state.pool.map(check_item, batch["asm"], batch["driver"], batch["tests"].to_list(), extra_tests))
    verdicts = dict(Counter(result.verdict for result in results))
    print(f"scored {len(items)} in {time.monotonic() - start:.1f} s: {verdicts}", flush=True)
    # An error of our own must stop training, not count as a reward of 0
    if infra := [result.stderr for result in results if result.verdict == "infra_err"]:
        raise HTTPException(503, infra)
    return results
