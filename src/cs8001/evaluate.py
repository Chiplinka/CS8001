"""Generate translations with sampling or beam search, and score them."""

import json
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import tyro

from cs8001.tasks import hash_ids


def post_scores(items: list[dict]) -> list[dict]:
    """Send model outputs to the scoring server."""
    return httpx.post("http://127.0.0.1:8765/score", json=items, timeout=1200).raise_for_status().json()


def score_rows(rows: list[dict]) -> list[dict]:
    """Add the verdicts to the generated rows."""
    items = [{"task_id": row["task_id"], "completion": row["raw"]} for row in rows]
    results = [result for batch in batched(items, 128) for result in post_scores(list(batch))]
    for row, result in zip(rows, results, strict=True):
        row.update(verdict=result["verdict"], tests=result["tests"], passed=result["passed"])
    return rows


def read_remaining(tasks: Path, out: Path) -> pl.DataFrame:
    """Read the tasks that have no output yet, in a fixed random order."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pl.Series(dtype=pl.String)
    if out.exists() and out.stat().st_size:
        done = pl.read_ndjson(out, infer_schema_length=None)["task_id"]
    rows = pl.read_ndjson(tasks).select("task_id", "prompt")
    order = hash_ids(rows["task_id"], "census-2026-11-11")
    return rows.sort(order).with_row_index("rank").filter(~pl.col("task_id").is_in(done.implode()))


def append_rows(rows: list[dict], out: Path) -> None:
    """Add rows to the output file, so that a stopped run can continue."""
    with out.open("a") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{out}: {len(rows)} more rows", flush=True)


def sample(model: str, tasks: Path, out: Path, dtype: str = "bfloat16", samples: int = 16, temperature: float = 1.0) -> None:
    """Sample several outputs per task with vLLM."""
    from vllm import LLM, SamplingParams

    remaining = read_remaining(tasks, out)
    if remaining.is_empty():
        return
    llm = LLM(model=model, dtype=dtype, gpu_memory_utilization=0.85, max_model_len=32768, seed=0)
    # Some library versions misread this setting of the model, which silently spoils every output
    assert llm.llm_engine.model_config.hf_config.rope_parameters["rope_theta"] == 1e6
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(n=samples, temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0, max_tokens=16384)
    for chunk in remaining.iter_slices(64):
        prompts = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                   for prompt in chunk["prompt"].to_list()]
        rows = [{"rank": task["rank"], "task_id": task["task_id"], "sample": number, "new_tokens": len(output.token_ids),
                 "finish_reason": output.finish_reason, "raw": output.text}
                for task, result in zip(chunk.to_dicts(), llm.generate(prompts, params, use_tqdm=False), strict=True)
                for number, output in enumerate(result.outputs)]
        append_rows(score_rows(rows), out)


def beam_search(model: str, tasks: Path, out: Path, scored: bool) -> None:
    """Generate one output per task with beam search, as `gg/eval/eval_huamaneval.py` does but without random sampling."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    remaining = read_remaining(tasks, out)
    if remaining.is_empty():
        return
    max_total_tokens = 32000
    revision = "0444a378f384300187c7f43914fc986a81ff051a" if model == "ahmedheakl/gg-armv8-O2" else "main"
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    network = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                   device_map="cuda")
    assert abs(float(network.model.rotary_emb.inv_freq[1]) - 1e6 ** (-2 / 128)) < 5e-3, "rope_theta is not 1e6"
    for task in remaining.iter_rows(named=True):
        text = tokenizer.apply_chat_template(task["prompt"], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(network.device)
        prompt_tokens = inputs.input_ids.shape[1]
        new = []
        if prompt_tokens < max_total_tokens:
            new = network.generate(**inputs, generation_config=GenerationConfig(
                num_beams=8, do_sample=False, repetition_penalty=1.1, temperature=None, top_k=None, top_p=None,
                cache_implementation=None, max_new_tokens=max_total_tokens - prompt_tokens))[0, prompt_tokens:]
        row = {"task_id": task["task_id"], "prompt_tokens": prompt_tokens, "new_tokens": len(new),
               "raw": tokenizer.decode(new, skip_special_tokens=True)}
        append_rows(score_rows([row]) if scored else [row], out)


def name_run(model: str) -> str:
    """Name a model by its run and step, as in `grpo_seed0_368`."""
    if model == "ahmedheakl/gg-armv8-O2":
        return "gg"
    run, step = re.search(r"runs/([^/]+)(?:/(?:checkpoint-|global_step_)(\d+))?", model).groups()
    return f"{run}_{step}" if step else run


def run_in_new_process(function: Callable[..., None], *args: Any) -> None:
    """Run a function in a process of its own."""
    # A new process starts with an empty GPU
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        pool.submit(function, *args).result()


def evaluate_samples(benchmark: str, models: tuple[str, ...], /, temperature: float = 1.0, samples: int = 16) -> None:
    """Sample from each model on a benchmark."""
    for model in models:
        run = name_run(model) if temperature == 1 else f"{name_run(model)}_T{temperature:g}"
        out = Path("results", benchmark, f"{run}_sample16.jsonl")
        run_in_new_process(sample, model, Path("data/benchmarks", f"{benchmark}.jsonl"), out, "bfloat16", samples, temperature)


def evaluate_beam_search(benchmark: str, models: tuple[str, ...], /) -> None:
    """Run beam search with each model on a benchmark."""
    for model in models:
        out = Path("results", benchmark, f"{name_run(model)}_beam8.jsonl")
        run_in_new_process(beam_search, model, Path("data/benchmarks", f"{benchmark}.jsonl"), out, benchmark != "bringup")


def main() -> None:
    tyro.extras.subcommand_cli_from_dict({"sampling": evaluate_samples, "beam-search": evaluate_beam_search})
