"""Run the online judges' full tests and BringUp's own tests on the model outputs."""

import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from cs8001.harness import execute, grade, link
from cs8001.tasks import write_rows


def run_tests(asm: str, tests: list[dict[str, str]]) -> str:
    """Run one translation on the full tests, up to the first failure."""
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
    """Run the full tests on the outputs that passed the sample tests. The others count as failures."""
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


def score_bringup(path: Path) -> pl.DataFrame:
    """Run GG's BringUp Makefile on the translated programs."""
    source = Path("gg/eval/bringup-bench")
    generated = {row["task_id"].removesuffix(".s"): row["raw"].split("```armasm\n")[-1].split("```")[0]
                 for row in pl.read_ndjson(path).iter_rows(named=True)}
    programs = re.search(r"^BMARKS = (.*)$", source.joinpath("Makefile").read_text(), re.M).group(1).split()
    if set(generated) != set(programs):
        raise ValueError(f"{path} and the bench differ: {sorted(set(generated) ^ set(programs))}")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        bench = Path(tmp, "bench")
        shutil.copytree(source, bench)
        for program, asm in generated.items():
            bench.joinpath(program, f"{program}.s").write_text(asm)
        for program in programs:
            output = Path(tmp, f"{program}.log")
            with output.open("w") as file:
                subprocess.run(["make", "run-tests", "TARGET=host", f"TARGET_BMARKS={program}"], cwd=bench, stdout=file,
                               stderr=subprocess.STDOUT)
            text = output.read_text(errors="replace")
            if f"SUCCESS: {program}" not in text and f"FAILURE: {program}" not in text:
                raise ValueError(f"{program}: the Makefile reported neither SUCCESS nor FAILURE")
            rows.append({"task_id": program, "passed": f"SUCCESS: {program}" in text})
            # A program that timed out can keep running
            subprocess.run(["pkill", "-9", "-f", f"^\\./{re.escape(program)}\\.host"])
    return pl.DataFrame(rows)


def main() -> None:
    """Score every result file that has no full test results yet."""
    paths = ["data/codenet/official_tests.parquet", "data/codeforces/official_tests.parquet"]
    tests = dict(pl.concat([pl.read_parquet(path) for path in paths]).iter_rows())
    for path in sorted(Path("results").glob("*/*.jsonl")):
        out = path.with_name(f"{path.stem}.official.jsonl")
        if path.name.endswith(".official.jsonl") or path.parent.name == "humaneval" or out.exists():
            continue
        write_rows(score_bringup(path) if path.parent.name == "bringup" else score_official(path, tests), out)
