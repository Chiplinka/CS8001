"""Build the Codeforces validation tasks: accepted C solutions with the official tests of their problems."""

import re
import resource
import tempfile
from pathlib import Path

import polars as pl

from cs8001.harness import compile_c, execute, grade, link
from cs8001.tasks import assign_splits, build_in_parts, download_dataset, format_prompt, group_by_tests, hash_ids, write_rows

mingw = re.compile(r"%I64|__int64|<windows\.h>|<conio\.h>")


def download() -> None:
    """Download problems with complete tests and up to 10 C solutions for each, and keep the validation half."""
    codeforces = download_dataset("open-r1/codeforces", "fbe3f6e903ee854eec2e69e9d96d0306cde59baf")
    submissions = download_dataset("open-r1/codeforces-submissions", "07e7bf31f284b0e90e02dfc7ab675d5821e1c068")
    seed = "codeforces-2026-11-22"
    test = pl.element().struct
    problems = (
        pl.scan_parquet(codeforces)
        .filter(
            pl.col("input_mode") == "stdio",
            pl.col("generated_checker").is_null(),
            pl.col("interaction_format").is_null(),
            pl.col("official_tests_complete"),
            pl.col("official_tests").list.eval(test.field("output")).list.n_unique() >= 2,
            pl.col("examples").list.len() >= 1,
        )
        .select(
            problem_id=pl.col("id").str.replace("/", "", literal=True),
            examples=pl.col("examples").list.eval(pl.struct(input=test.field("input").str.strip_chars(),
                                                            output=test.field("output").str.strip_chars())),
            tests=pl.col("official_tests").list.eval(pl.struct(
                input=test.field("input").str.replace_all("\r\n", "\n", literal=True),
                output=test.field("output").str.replace_all("\r\n", "\n", literal=True))),
        )
        .collect()
    )
    solutions = (
        pl.scan_parquet(submissions)
        .filter(pl.col("programmingLanguage").is_in(["GNU C", "GNU C11"]), verdict="OK")
        .select(problem_id=pl.col("problem_id").str.replace("/", "", literal=True), solution_id="submission_id", c="source")
        .join(problems.lazy().select("problem_id"), on="problem_id", how="semi")
        .collect()
        .sort("problem_id", pl.col("solution_id").cast(pl.Int64))
        .with_columns(key=pl.col("c").str.replace_all(r"\s+", ""))
        .unique(["problem_id", "key"], keep="first", maintain_order=True)
    )
    solutions = (
        solutions.sort("problem_id", hash_ids(solutions["solution_id"], seed))
        .group_by("problem_id", maintain_order=True)
        .agg(solutions=pl.struct("solution_id", "c").head(10))
    )
    problems = problems.join(solutions, on="problem_id", validate="1:1").with_columns(group=group_by_tests("examples"))
    splits = assign_splits(problems["group"], seed, {"val": 0.5, "test": 0.5})
    write_rows(problems.filter(splits == "val").drop("group").sort("problem_id"), "data/codeforces/problems.parquet")


def run_tests(asm: str, tests: list[dict[str, str]]) -> tuple[str, float]:
    """Run a program on the tests. Return one letter per test (see `grade`) and the CPU time of the slowest one."""
    with tempfile.TemporaryDirectory(prefix="gg-cf-") as tmp:
        work = Path(tmp).resolve()
        if link(work, asm, []) is not None:
            return "L", 0.0
        outcomes, slowest = "", 0.0
        for test in tests:
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            finished = execute(work, test["input"] + "\n")
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            slowest = max(slowest, after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime)
            outcomes += grade(finished, test["output"])
            if outcomes.endswith("T"):
                break
    return outcomes, slowest


def build_problem(problem: dict) -> list[dict]:
    """Compile a problem's solutions and run each one on all tests."""
    rows = []
    for rank, solution in enumerate(problem["solutions"]):
        x86, arm = compile_c(solution["c"], "x86"), compile_c(solution["c"], "arm")
        outcomes, cpu = run_tests(arm, problem["examples"] + problem["tests"]) if arm is not None else (None, None)
        rows.append({"problem_id": problem["problem_id"], "rank": rank, **solution, "x86": x86, "arm": arm,
                     "outcomes": outcomes, "cpu": cpu})
    return rows


def has_one_answer(solutions: list[dict], tests: int) -> bool:
    """Check that a problem has one right output, by how many accepted solutions disagree with the tests."""
    # Count solutions that ran every test, without code that only works on Windows
    finished = [solution["outcomes"] for solution in solutions
                if solution["outcomes"] is not None and len(solution["outcomes"]) == tests
                and set(solution["outcomes"]) <= set("PSKW") and not mingw.search(solution["c"])]
    # These solutions were accepted, so a wrong output suggests that the problem has more than one right answer
    dissenting = sum("W" in outcomes for outcomes in finished)
    return dissenting < 2 or dissenting < 0.2 * len(finished)


def build(workers: int) -> None:
    """Pick one reference solution for each problem that has a single right output."""
    problems = pl.read_parquet("data/codeforces/problems.parquet")
    built = build_in_parts(problems, "data/codeforces/built", 50, build_problem, {
        "problem_id": pl.String, "rank": pl.Int64, "solution_id": pl.String, "c": pl.String, "x86": pl.String,
        "arm": pl.String, "outcomes": pl.String, "cpu": pl.Float64}, workers)
    solutions = built.partition_by("problem_id", as_dict=True)
    references = []
    for problem in problems.iter_rows(named=True):
        tests = len(problem["examples"]) + len(problem["tests"])
        rows = solutions[problem["problem_id"],].sort("rank").to_dicts()
        passing = [row for row in rows if row["x86"] is not None and row["outcomes"] == "P" * tests
                   and row["cpu"] <= 1.0]
        if passing and has_one_answer(rows, tests):
            references.append(passing[0])
    candidates = pl.DataFrame(references).join(problems, on="problem_id", validate="1:1").select(
        "c", task_id=pl.format("codeforces/{}/{}", "problem_id", "solution_id"), arm_ref="arm", tests="examples",
        prompt=format_prompt())
    write_rows(candidates, "data/codeforces/candidates.jsonl")


def write_tasks() -> None:
    """Write the tasks whose program has no copy in the training data."""
    contaminated = pl.read_parquet("data/codeforces/decontam.parquet").filter("drop")["item_id"].unique()
    tasks = pl.read_ndjson("data/codeforces/candidates.jsonl").drop("c").sort("task_id").filter(
        ~pl.col("task_id").is_in(contaminated.implode()))
    problem_id = pl.col("task_id").str.split("/").list.get(1)
    write_rows(pl.read_parquet("data/codeforces/problems.parquet", columns=["problem_id", "tests"]).join(
        tasks.select(problem_id=problem_id), on="problem_id", how="semi"), "data/codeforces/official_tests.parquet")
    write_rows(tasks, "data/codeforces/val.jsonl")
    # 611B exceeds the context, and beam search on 958A1 takes hours
    write_rows(tasks.filter(~problem_id.is_in(["611B", "958A1"])), "data/benchmarks/codeforces_val.jsonl")
