"""Build the CodeNet tasks: accepted C solutions with the sample tests of their problems."""

import json
import re
import time
from pathlib import Path

import httpx
import lxml.html
import polars as pl

from cs8001.harness import check_stdio, compile_c
from cs8001.tasks import (assign_splits, build_in_parts, count_tokens, download_dataset, format_prompt, group_by_tests,
                          hash_ids, write_rows)


sample_input = re.compile(r"sample input|入力例|サンプル入力|^入力\s*\d+$", re.IGNORECASE)
sample_output = re.compile(r"sample output|output for (?:the )?sample|出力例|サンプル出力|^出力\s*\d+$", re.IGNORECASE)


def parse_samples(statement: str) -> list[dict[str, str]] | None:
    """Read the sample tests from a problem statement. Return None if inputs and outputs do not match up."""
    inputs, outputs, wanted = [], [], None
    for element in lxml.html.fragment_fromstring(statement, create_parent="div").iter(
        "h1", "h2", "h3", "h4", "h5", "h6", "pre"
    ):
        if element.tag != "pre":
            heading = element.text_content().strip()
            wanted = outputs if sample_output.search(heading) else inputs if sample_input.search(heading) else None
        elif wanted is not None:
            wanted.append(element.text_content().strip())
            wanted = None
    if len(inputs) != len(outputs):
        return None
    return [{"input": i, "output": o} for i, o in dict.fromkeys(zip(inputs, outputs))]


def download(seed: str) -> None:
    """Download the programs and problems, and split the problems into train, validation and test."""
    codenet = download_dataset("iNeil77/CodeNet", "1e28cfa9f8eb2df763ad2514af11afd6e92dd07a", "C/*.parquet")
    metadata = download_dataset("Elfsong/codenet_metadata", "b0e26431ba12f23ce6a4e4baf50980407cedcf54")
    solutions = (
        pl.scan_parquet(codenet)
        .filter(status="Accepted")
        .select(problem_id="p_id", solution_id="s_id", aoj=pl.col("original_language") == "C", c="code")
        .collect()
        .sort("problem_id", "solution_id")
        # Keep one of the solutions that differ only in whitespace
        .with_columns(key=pl.col("c").str.replace_all(r"\s+", ""))
        .unique(["problem_id", "key"], keep="first", maintain_order=True)
    )
    problems = (
        pl.read_parquet(metadata)
        .select(problem_id="id", title=pl.col("slug_name").str.strip_chars(), statement="pretty_content",
                sample_input=pl.col("test_cases").list.first().list.first().str.strip_chars())
        .join(solutions.group_by("problem_id").agg(pl.col("aoj").first()), on="problem_id", validate="1:1")
        .with_columns(samples=pl.col("statement").map_elements(
            parse_samples, return_dtype=pl.List(pl.Struct({"input": pl.String, "output": pl.String}))))
        .with_columns(
            group=group_by_tests("samples"),
            # With fewer than two different outputs, a program that prints a constant would pass
            rl=(pl.col("samples").list.eval(pl.element().struct.field("output")).list.n_unique() >= 2).fill_null(False),
        )
        .sort("problem_id")
    )
    splits = assign_splits(problems["group"], seed, {"train": 0.6, "val": 0.2, "test": 0.2})
    problems = problems.with_columns(split=pl.when("rl").then(splits).otherwise(pl.lit("sft_only")))
    write_rows(problems.select("problem_id", "aoj", "title", "split", "samples", "sample_input"),
               "data/codenet/problems.parquet")
    write_rows(solutions.join(problems, on="problem_id", validate="m:1", maintain_order="left")
               .select("problem_id", "solution_id", "split", "c"), "data/codenet/solutions.parquet")


def build_solution(row: dict) -> list[dict]:
    """Compile a solution to x86 and ARM, and check its ARM version on the sample tests."""
    x86, arm = compile_c(row["c"], "x86"), compile_c(row["c"], "arm")
    reference = check_stdio(arm, row["samples"]) if row["samples"] is not None and arm is not None else None
    return [{"solution_id": row["solution_id"], "x86": x86, "arm": arm, "ref_verdict": reference and reference.verdict}]


def build(workers: int, max_prompt_tokens: int, seed: str) -> None:
    """Build all solutions and write the tasks of each split."""
    samples = pl.read_parquet("data/codenet/problems.parquet", columns=["problem_id", "samples"])
    solutions = pl.read_parquet("data/codenet/solutions.parquet").join(samples, on="problem_id", validate="m:1")
    rows = solutions.with_columns(samples=pl.when(pl.col("split") != "sft_only").then("samples")).sort(
        pl.col("split") == "sft_only", "problem_id", "solution_id")
    built = build_in_parts(rows, "data/codenet/built", 5000, build_solution,
                           {"solution_id": pl.String, "x86": pl.String, "arm": pl.String, "ref_verdict": pl.String}, workers)
    tasks = solutions.filter(pl.col("split") != "sft_only").join(built.filter(ref_verdict="pass"), on="solution_id",
                                                                  validate="1:1")
    tasks = (
        tasks.sort("problem_id", hash_ids(tasks["solution_id"], seed))
        .unique(["problem_id", "x86"], keep="first", maintain_order=True)
        # Remove programs that appear under more than one problem
        .filter(~pl.col("x86").is_duplicated())
        .filter(pl.int_range(pl.len()).over("problem_id")
                < pl.col("split").replace_strict({"train": 10, "val": 1, "test": 1}))
        .select("split", task_id=pl.format("codenet/{}/{}", "problem_id", "solution_id"), arm_ref="arm", tests="samples",
                prompt=format_prompt())
    )
    for split in ["train", "val", "test"]:
        write_rows(tasks.filter(split=split).drop("split"), f"data/codenet/{split}.jsonl")
    for split in ["val", "test"]:
        fitting = tasks.filter(split=split).drop("split").filter(count_tokens(pl.col("prompt")) <= max_prompt_tokens)
        write_rows(fitting, f"data/benchmarks/codenet_{split}.jsonl")


def fetch(client: httpx.Client, path: str) -> str | None:
    """Download a file from AOJ, or read it from disk if we already have it. Return None if AOJ does not have it."""
    saved = Path("data/codenet/aoj_cache", path)
    if not saved.exists():
        time.sleep(1.0)
        response = client.get(f"https://judgedat.u-aizu.ac.jp/testcases/{path}")
        if response.status_code == 404:
            return None
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.with_name(f"{saved.name}.part").write_bytes(response.raise_for_status().content)
        saved.with_name(f"{saved.name}.part").replace(saved)
    return saved.read_bytes().decode()


def fetch_tests(client: httpx.Client, aoj_id: str) -> list[dict[str, str]] | None:
    """Download all tests of an AOJ problem."""
    header = fetch(client, f"{aoj_id}/header")
    return header and [{"input": fetch(client, f"{aoj_id}/{case['serial']}/in"),
                        "output": fetch(client, f"{aoj_id}/{case['serial']}/out")} for case in json.loads(header)["headers"]]


def download_official_tests() -> None:
    """Download AOJ's full tests for the validation and test problems."""
    problems = pl.read_parquet("data/codenet/problems.parquet").filter("aoj", pl.col("split").is_in(["val", "test"]))
    rows = []
    with httpx.Client(headers={"User-Agent": "cs8001-research"}, timeout=120, follow_redirects=True,
                      transport=httpx.HTTPTransport(retries=5)) as client:
        listed = client.get("https://onlinejudge.u-aizu.ac.jp/api/problems",
                            params={"page": 0, "size": 100_000}).raise_for_status().json()
        aoj = pl.DataFrame(listed).select(aoj_id="id", title=pl.col("name").str.strip_chars())
        for problem in problems.join(aoj, on="title").sort("aoj_id").iter_rows(named=True):
            samples = json.loads(fetch(client, f"samples/{problem['aoj_id']}") or "[]")
            # A title can match the wrong problem, so the sample input must match too
            if problem["sample_input"] in [case["in"].strip() for case in samples]:
                rows.append({"problem_id": problem["problem_id"], "tests": fetch_tests(client, problem["aoj_id"])})
    schema = {"problem_id": pl.String, "tests": pl.List(pl.Struct({"input": pl.String, "output": pl.String}))}
    tests = pl.DataFrame(rows, schema=schema).filter(
        pl.col("tests").list.eval(pl.element().struct.field("output")).list.n_unique() >= 2)
    if tests["problem_id"].is_duplicated().any():
        raise ValueError(f"CodeNet problems that match two AOJ problems: {tests.filter(pl.col('problem_id').is_duplicated())}")
    write_rows(tests, "data/codenet/official_tests.parquet")
