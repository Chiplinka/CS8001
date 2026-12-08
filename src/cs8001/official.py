import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from cs8001.harness import execute, grade, link
from cs8001.tasks import write_rows


def run_tests(asm: str, tests: list[dict[str, str]]) -> str:
    with tempfile.TemporaryDirectory(prefix="gg-official-") as tmp:
        work = Path(tmp).resolve()
        if failure := link(work, asm, []):
            return failure.verdict
        for test in tests:
            finished = execute(work, test["input"] + "\n")
            if finished is None:
                return "timeout"
            match grade(finished, test["output"]):
                case "P":
                    pass
                case "T" | "C":
                    return "crash"
                case _:
                    return "wrong_output"
    return "pass"


def score_official(path: Path, tests: dict[str, list[dict[str, str]]]) -> pl.DataFrame:
    rows = pl.read_ndjson(path, infer_schema_length=None)
    rows = rows.with_columns(asm=pl.col("raw").str.extract(r"(?s)(?:.*```armasm\n)?(.*?)(?:```|$)", 1),
                             problem_id=pl.col("task_id").str.split("/").list.get(1),
                             sample=pl.col("sample") if "sample" in rows.columns else pl.lit(0)
                             ).filter(pl.col("problem_id").is_in(list(tests)))
    passing = rows.filter("passed")
    with ProcessPoolExecutor(6) as pool:
        verdicts = list(pool.map(run_tests, passing["asm"], [tests[problem] for problem in passing["problem_id"]]))
    return rows.join(passing.select("task_id", "sample", official=pl.Series(verdicts, dtype=pl.String)), on=["task_id", "sample"],
                     how="left", maintain_order="left").select(
        "task_id", "sample", sample_passed="passed", official_passed=pl.col("official").eq_missing("pass"),
        verdict=pl.col("official").fill_null("sample_fail"))


def main() -> None:
    paths = ["data/codenet/official_tests.parquet", "data/codeforces/official_tests.parquet"]
    tests = dict(pl.concat([pl.read_parquet(path) for path in paths]).iter_rows())
    for path in sorted(Path("results").glob("*/*.jsonl")):
        out = path.with_name(f"{path.stem}.official.jsonl")
        if path.name.endswith(".official.jsonl") or path.parent.name in ("humaneval", "bringup") or out.exists():
            continue
        write_rows(score_official(path, tests), out)
