"""Build all data with one command, `cs8001-build-data`. Steps whose output exists are skipped."""

import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
import tyro

from cs8001 import codeforces, codenet, decontam
from cs8001.harness import check, check_stdio, compile_c
from cs8001.tasks import count_tokens, download_dataset, extract_x86, format_prompt, write_rows


def format_completion() -> pl.Expr:
    """Write the `arm` column as the assistant's answer."""
    return pl.concat_list(pl.struct(role=pl.lit("assistant"), content=pl.format("```armasm\n{}\n```", "arm")))


def fit_context(max_prompt_tokens: int) -> pl.Expr:
    """Check that the prompt and the answer fit in the model's context."""
    return (count_tokens(format_prompt()) <= max_prompt_tokens) & (count_tokens(format_completion()) <= 16320)


def find_definitions(text: pl.Expr) -> pl.Expr:
    """Find the names of the functions that C code defines."""
    definition = r"(?m)^[A-Za-z_][\w \t\*]*?\b([A-Za-z_]\w*)\s*\([^;{)]*\)\s*\{"
    return text.str.extract_all(definition).list.eval(pl.element().str.extract(definition, 1))


def build_mbpp_task(task: dict) -> dict:
    """Compile an MBPP problem, and test its ARM version and an empty translation."""
    x86, arm = compile_c(task["code"], "x86"), compile_c(task["code"], "arm")
    return {"task_id": task["task_id"], "driver": task["driver"], "x86": x86, "arm_ref": arm,
            "ref_verdict": check(arm or "", task["driver"]).verdict,
            "neg_verdict": check("\t.text\n", task["driver"]).verdict}


def build_mbpp(workers: int) -> None:
    """Build the MBPP tasks, each with a C driver that tests the translated function."""
    # The driver and the translation both define the helper functions. Weak symbols let them link together
    shared = (
        find_definitions(pl.concat_str("func_dep", "func"))
        .list.set_intersection(find_definitions(pl.concat_str("func_dep", "test")))
        .list.set_difference(pl.lit(["main", "func0"]))
        .list.sort()
    )
    prototype = pl.col("func").str.extract(r"(?:^|\n)([^\n;{}#]*\bfunc0\s*\([^{]*)\{", 1).str.strip_chars() + ";"
    tasks = decontam.read_mbpp_source().select(
        "task_id", code="c",
        driver=pl.concat_str(
            shared.list.eval(pl.format("#pragma weak {}\n", pl.element())).list.join(""),
            "func_dep", pl.lit("\n"), prototype, pl.lit("\n"), "test",
        ),
    ).drop_nulls("driver")
    with ProcessPoolExecutor(workers) as pool:
        built = pl.DataFrame(list(pool.map(build_mbpp_task, tasks.to_dicts(), chunksize=4)))
    write_rows(built.drop_nulls(["x86", "arm_ref"]), "data/mbpp/built.parquet")


def write_mbpp() -> None:
    """Split the MBPP tasks into training and validation."""
    # The reference must pass, and an empty translation must fail to link
    mbpp = pl.read_parquet("data/mbpp/built.parquet").filter(ref_verdict="pass", neg_verdict="link_err")
    # Some tasks have the same program, so split by program
    dev_x86 = mbpp["x86"].unique(maintain_order=True).sample(fraction=0.1, seed=0)
    in_dev = pl.col("x86").is_in(dev_x86.implode())
    # Near-copies of HumanEval-C problems
    excluded = [f"mbpp/{number}" for number in (1, 31, 32, 67, 98, 499, 556, 604, 686, 754, 812, 872, 957)]
    kept = mbpp.filter(~pl.col("task_id").is_in(excluded))
    columns = ["task_id", "arm_ref", "driver", format_prompt().alias("prompt")]
    write_rows(kept.filter(~in_dev).select(columns), "data/mbpp/train.jsonl")
    write_rows(kept.filter(in_dev).select(columns), "data/mbpp/dev.jsonl")


def write_humaneval() -> None:
    """Write the HumanEval-C tasks from GG's benchmark."""
    tasks = (
        pl.read_parquet(download_dataset("ahmedheakl/gg-bench-armv8-O2", "32a82dd9c54ffbe0270e228b3339e77928a39748"))
        .join(decontam.read_humaneval_source(), on="file", validate="1:1", maintain_order="left")
        .select("task_id", arm_ref="arm", driver="test", prompt=format_prompt())
    )
    write_rows(tasks, "data/benchmarks/humaneval.jsonl")


def write_bringup() -> None:
    """Write the BringUp tasks from GG's benchmark."""
    tasks = decontam.read_bringup().sort("file").select(task_id="file", prompt=format_prompt())
    write_rows(tasks, "data/benchmarks/bringup.jsonl")


def read_pairs(path: str) -> pl.DataFrame:
    """Read a task file as pairs of x86 and ARM assembly."""
    return pl.read_ndjson(path).select(source=pl.col("task_id").str.extract(r"^([^/]+)/"), document_id="task_id",
                                       x86=extract_x86(), arm="arm_ref")


def write_sft(max_prompt_tokens: int) -> None:
    """Write the SFT data: GG's pairs and CodeNet, without duplicates, copies and RL tasks."""
    fits = fit_context(max_prompt_tokens)
    conversation = {"prompt": format_prompt(), "completion": format_completion()}
    solutions = pl.scan_parquet("data/codenet/solutions.parquet").filter(split="sft_only")
    sources = [
        solutions.join(pl.scan_parquet("data/codenet/built/part-*.parquet"), on="solution_id")
        .filter(pl.col("x86").is_not_null() & pl.col("arm").is_not_null())
        .select("x86", "arm", source=pl.lit("codenet"), document_id=pl.format("codenet/{}/{}", "problem_id", "solution_id")),
        pl.scan_parquet(decontam.download_gg_pairs()).select("x86", "arm", source=pl.format("gg/{}", "source"), document_id="file"),
    ]
    # A longer text cannot fit: 16320 tokens of at most 128 bytes each
    tokenizable = pl.max_horizontal(pl.col("x86", "arm").str.len_bytes()) <= 2_088_960
    keys = pl.concat([frame.filter(tokenizable).select("document_id", key=pl.col("x86").hash(), fits=fits)
                      .collect(engine="streaming").sort("document_id") for frame in sources])
    rl_pairs = pl.concat([read_pairs("data/mbpp/train.jsonl"), read_pairs("data/codenet/train.jsonl")])
    rl_keys = rl_pairs.select(pl.col("x86").hash())["x86"]
    contaminated = pl.read_parquet("data/decontam/pairs.parquet").filter("drop")["document_id"].unique()
    kept = keys.unique("key", keep="first", maintain_order=True).filter(
        "fits", ~pl.col("document_id").is_in(contaminated.implode()), ~pl.col("key").is_in(rl_keys.implode()))
    val = pl.concat([read_pairs("data/mbpp/dev.jsonl"), read_pairs("data/codenet/val.jsonl")]).filter(fits)
    write_rows(val.select("source", "document_id", **conversation), "data/sft/train/test.parquet")
    path = Path("data/sft/train/train.parquet")
    part = path.with_suffix(".tmp")
    pl.concat(sources).filter(pl.col("document_id").is_in(kept["document_id"].implode())).select(
        "source", "document_id", **conversation).sort("document_id").sink_parquet(part)
    documents = pl.read_parquet(part, columns=["document_id"])["document_id"]
    if documents.is_duplicated().any() or documents.is_in(contaminated.implode()).any():
        raise ValueError(f"duplicated or contaminated documents reached {part}")
    part.replace(path)


def write_rl(max_prompt_tokens: int) -> None:
    """Write the RL tasks, and the same tasks as training pairs for SFT on RL tasks."""
    tasks = pl.concat([read_pairs("data/mbpp/train.jsonl"), read_pairs("data/codenet/train.jsonl")])
    # Each task is also one of the programs to look for, so ignore matches between the tasks themselves
    contaminated = pl.read_parquet("data/decontam/pairs.parquet").filter(
        "drop", ~pl.col("item_id").is_in(tasks["document_id"].implode()))["document_id"]
    kept = tasks.filter(~pl.col("document_id").is_in(contaminated.implode()), fit_context(max_prompt_tokens))
    write_rows(kept.select(prompt=format_prompt(), completion=format_completion()), "data/sft/rl_tasks/train.parquet")
    write_rows(kept.select(task_id="document_id", prompt=format_prompt()), "data/rl/train.jsonl")


def check_generated_tests(problem: dict) -> list[dict]:
    """Save a problem's generated tests, and keep the tasks whose reference program passes them."""
    path = Path("data/codenet/generated_tests", f"{problem['problem_id']}.jsonl")
    tests = [{"input": test["input"].strip(), "output": test["output"]} for test in problem["test_cases"]]
    path.write_text("".join(json.dumps(test) + "\n" for test in tests))
    return [{"task_id": task_id, "tests": str(path)} for task_id, arm in zip(problem["task_id"], problem["arm_ref"])
            if check_stdio(arm, tests).passed]


def write_generated_tests(workers: int) -> None:
    """Add the generated tests of Code-Contests-Plus to the tasks of the RL training set."""
    generated = download_dataset("ByteDance-Seed/Code-Contests-Plus", "96c850540fade31d384a25766461e0da6b08f5fc",
                                 "ccplus_1x/*.parquet")
    tasks = pl.read_ndjson("data/rl/training_set.jsonl").select("task_id").join(
        pl.read_ndjson("data/codenet/train.jsonl").select("task_id", "arm_ref"), on="task_id", maintain_order="left"
    ).group_by(problem_id=pl.col("task_id").str.split("/").list.get(1), maintain_order=True).agg("task_id", "arm_ref")
    problems = tasks.join(
        pl.scan_parquet(generated).filter(pl.col("id").is_in(tasks["problem_id"].implode()))
        .select("id", "test_cases").collect(), left_on="problem_id", right_on="id", validate="1:1", maintain_order="left")
    Path("data/codenet/generated_tests").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers // 2) as pool:
        kept = [row for rows in pool.map(check_generated_tests, problems.iter_rows(named=True)) for row in rows]
    write_rows(pl.DataFrame(kept), "data/codenet/generated_tests/index.jsonl")


def run_step(output: str, step: Callable[..., None], *args: Any) -> None:
    """Run a step unless its output exists."""
    if Path(output).exists():
        print(f"skip {step.__name__}: {output} exists")
    else:
        step(*args)


def build_data(workers: int = 8, max_prompt_tokens: int = 16256, codenet_seed: str = "codenet-2026-11-07") -> None:
    """Run every step in order. The generated tests need the RL training set, so they run the second time."""
    run_step("data/mbpp/built.parquet", build_mbpp, workers)
    run_step("data/mbpp/dev.jsonl", write_mbpp)
    run_step("data/benchmarks/humaneval.jsonl", write_humaneval)
    run_step("data/benchmarks/bringup.jsonl", write_bringup)
    run_step("data/codenet/solutions.parquet", codenet.download, codenet_seed)
    run_step("data/benchmarks/codenet_test.jsonl", codenet.build, workers, max_prompt_tokens, codenet_seed)
    run_step("data/codenet/official_tests.parquet", codenet.download_official_tests)
    run_step("data/decontam/anghabench.parquet", decontam.download_anghabench)
    run_step("data/decontam/planted.parquet", decontam.plant, workers)
    run_step("data/decontam/pairs.parquet", decontam.find_copies, decontam.read_items, "data/decontam/pairs.parquet", workers)
    run_step("data/sft/train/train.parquet", write_sft, max_prompt_tokens)
    run_step("data/rl/train.jsonl", write_rl, max_prompt_tokens)
    run_step("data/codeforces/problems.parquet", codeforces.download)
    run_step("data/codeforces/candidates.jsonl", codeforces.build, workers)
    run_step("data/codeforces/decontam.parquet", decontam.find_copies, decontam.read_codeforces_items,
             "data/codeforces/decontam.parquet", workers)
    run_step("data/benchmarks/codeforces_val.jsonl", codeforces.write_tasks)
    if Path("data/rl/training_set.jsonl").exists():
        run_step("data/codenet/generated_tests/index.jsonl", write_generated_tests, workers)


def main() -> None:
    tyro.cli(build_data)
