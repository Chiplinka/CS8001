"""Helpers shared by the steps that build the data."""

import functools
import hashlib
import itertools
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download, snapshot_download
from tokenizers import Tokenizer


def format_prompt() -> pl.Expr:
    """Write the `x86` column as a chat prompt, with GG's wording."""
    text = pl.format("Convert the following x86 assembly code to ARM assembly:\n```x86asm\n{}\n```", "x86")
    return pl.concat_list(pl.struct(role=pl.lit("user"), content=text))


def get_text(messages: pl.Expr) -> pl.Expr:
    """Get the text of a one-message conversation."""
    return messages.list.first().struct.field("content")


def extract_x86() -> pl.Expr:
    """Get the x86 assembly back from the prompt."""
    return get_text(pl.col("prompt")).str.extract(r"(?s)```x86asm\n(.*)\n```$", 1)


def download_dataset(repo: str, revision: str, files: str = "data/*.parquet") -> Path:
    """Download one version of a Hugging Face dataset and return the folder with its files."""
    folder = snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=files)
    return Path(folder, files).parent


@functools.cache
def load_tokenizer() -> Tokenizer:
    """Load GG's tokenizer once per process."""
    return Tokenizer.from_file(hf_hub_download("ahmedheakl/gg-armv8-O2", "tokenizer.json",
                                               revision="0444a378f384300187c7f43914fc986a81ff051a"))


def count_tokens(messages: pl.Expr) -> pl.Expr:
    """Count the tokens of each message."""

    def count_batch(texts: pl.Series) -> pl.Series:
        return pl.Series([len(encoding.ids) for encoding in load_tokenizer().encode_batch(texts.to_list())], dtype=pl.Int64)

    return get_text(messages).map_batches(count_batch, return_dtype=pl.Int64, is_elementwise=True)


def hash_ids(ids: pl.Series, seed: str) -> pl.Series:
    """Hash ids with a seed, to put them in a random order that never changes."""
    return pl.Series([hashlib.sha256(f"{seed}:{value}".encode()).hexdigest() for value in ids], dtype=pl.String)


def assign_splits(groups: pl.Series, seed: str, fractions: dict[str, float]) -> pl.Series:
    """Assign each group to a split by its hash, so a group is never divided between splits."""
    bounds = dict(zip(fractions, itertools.accumulate(fractions.values())))
    quantiles = [int(digest[:15], 16) / 16**15 for digest in hash_ids(groups, seed)]
    return pl.Series([next(split for split, bound in bounds.items() if quantile < bound) for quantile in quantiles],
                     dtype=pl.String)


def group_by_tests(tests: str) -> pl.Expr:
    """Group problems with the same tests, which are the same problem under two ids."""
    test = pl.element().struct
    key = pl.col(tests).list.eval(pl.concat_str(test.field("input"), pl.lit("\x1f"), test.field("output")))
    has_tests = pl.col(tests).list.len() > 0
    return pl.col("problem_id").min().over(
        pl.when(has_tests).then(key.list.sort().list.join("\x1e")).otherwise(pl.col("problem_id")))


def build_in_parts(rows: pl.DataFrame, folder: str, part_rows: int, build: Callable[[dict], list[dict]],
                   schema: dict[str, pl.DataType], workers: int) -> pl.DataFrame:
    """Run `build` on every row in parallel and save in parts, so that a stopped run can continue."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for number, start in enumerate(range(0, rows.height, part_rows)):
            part = Path(folder, f"part-{number:05d}.parquet")
            if part.exists():
                continue
            built = [row for result in pool.map(build, rows.slice(start, part_rows).to_dicts()) for row in result]
            pl.DataFrame(built, schema=schema).write_parquet(part.with_suffix(".tmp"))
            part.with_suffix(".tmp").replace(part)
            print(f"wrote {part}", flush=True)
    return pl.read_parquet(f"{folder}/part-*.parquet")


def write_rows(rows: pl.DataFrame, path: str | Path) -> None:
    """Write a table to a temporary file and then rename it, so that a file that exists is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    if path.suffix == ".jsonl":
        rows.write_ndjson(part)
    else:
        rows.write_parquet(part)
    part.replace(path)
    print(f"wrote {path}: {rows.height} rows", flush=True)
