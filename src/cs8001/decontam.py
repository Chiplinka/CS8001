"""Find copies of the evaluation programs in the training data, and check the search on copies that we plant.

The search compares normalized assembly and C code by the sequences of 13 tokens (13-grams) that they share.
"""

import hashlib
import itertools
import random
import re
import tarfile
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import polars as pl
from pygments.lexers import CLexer, GasLexer
from pygments.token import Comment, Keyword, Literal, Name, Text

from cs8001.harness import compile_c
from cs8001.tasks import download_dataset, extract_x86, write_rows

symbol = re.compile(r"^(_[\w$.]+):")
label = re.compile(r"^[\w$.]+:")
local_label = re.compile(r"^(?:LBB|LCPI|LJTI|Ltmp|Lloh|Lfunc|Lexception|LCFI|L_|l_)[\w.$]*:?$")
c_token = re.compile(r"[A-Za-z_]\w*|\d[\w.]*|->|\+\+|--|<<=?|>>=?|[<>=!]=|&&|\|\||[-+*/%&|^]=|[^\s\w]")
c_string = re.compile(r'"(?:\\.|[^"\\\n])*"')
c_char = re.compile(r"'(?:\\.|[^'\\\n])*'")
c_comment = re.compile(r"(?s)/\*.*?\*/|//[^\n]*")
c_directive = re.compile(r"(?m)^[ \t]*#[^\n]*")
c_keywords = frozenset([
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else", "enum", "extern", "float",
    "for", "goto", "if", "inline", "int", "long", "register", "restrict", "return", "short", "signed", "sizeof",
    "static", "struct", "switch", "typedef", "union", "unsigned", "void", "volatile", "while", "bool", "size_t", "NULL",
    "true", "false", "printf", "scanf", "malloc", "calloc", "realloc", "free", "strlen", "strcmp", "strcpy", "strcat",
    "memcpy", "memset", "sqrt", "pow", "abs", "fabs",
])


def split_functions(asm: str) -> dict[str, tuple[int, list[str]]]:
    """Split x86 assembly into functions. Return the number of instructions and the tokens of each one."""
    lines: dict[str, list[str]] = {}
    name = None
    for line in asm.splitlines():
        code = re.sub(r"(?:##|;).*$", "", line).strip()
        if match := symbol.match(code):
            name = match.group(1)
            lines[name] = []
        elif name is not None and code and not code.startswith("."):
            lines[name].append(code)
    functions, lexer = {}, GasLexer()
    for name, code in lines.items():
        instructions = sum(1 for line in code if not label.match(line))
        if instructions:
            tokens = [("L" if local_label.match(value) else value)
                      for kind, value in lexer.get_tokens("\n".join(code)) if kind not in Comment and value.strip()]
            functions[name] = (instructions, tokens)
    return functions


def tokenize_c(code: str) -> list[str]:
    """Split C code into tokens, replacing names, strings and characters, so that renaming does not hide a copy."""
    code = c_directive.sub(" ", c_comment.sub(" ", c_char.sub(" C ", c_string.sub(" S ", code))))
    return ["I" if (token[0].isalpha() or token[0] == "_") and token not in c_keywords else token
            for token in c_token.findall(code)]


def hash_tokens(tokens: list[str]) -> int:
    """Hash a list of tokens."""
    return int.from_bytes(hashlib.blake2b("\x1f".join(tokens).encode(), digest_size=8).digest())


def hash_ngrams(tokens: list[str]) -> set[int]:
    """Hash every sequence of 13 tokens."""
    size = 13
    return {hash_tokens(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def split_units(text: str, rule: str) -> list[list[str]]:
    """Split a program into what we compare: functions for assembly, the whole file for C."""
    match rule:
        case "asm":
            return [tokens for _, tokens in split_functions(text).values()]
        case "c":
            return [tokenize_c(text)]


def count_frequency(documents: tuple[str, ...], ngrams: frozenset[int], rule: str) -> tuple[Counter, int]:
    """Count in how many units each n-gram appears, and how many units there are."""
    counts: Counter = Counter()
    units = 0
    for text in documents:
        for tokens in split_units(text, rule):
            counts.update(hash_ngrams(tokens) & ngrams)
            units += 1
    return counts, units


def find_overlaps(documents: tuple[tuple[str, str], ...], index: dict[int, list[str]], sizes: dict[str, int], rule: str,
                  required: dict[int, list[str]], needed: dict[str, int]) -> list[tuple[str, str, str, float]]:
    """Find the evaluation programs that share code with each training document."""
    rows = []
    for document_id, text in documents:
        best: dict[str, float] = {}
        digests = set()
        for tokens in split_units(text, rule):
            digests.add(hash_tokens(tokens))
            shared = Counter(key for ngram in hash_ngrams(tokens) & index.keys() for key in index[ngram])
            for key, count in shared.items():
                item = key.split("::")[0]
                # Score: the share of the evaluation program's rare n-grams that one function or file contains
                best[item] = max(best.get(item, 0.0), count / sizes[key])
        rows += [(document_id, item, rule, score) for item, score in best.items() if score >= 0.2]
        # Exact copy: the document has every function of the evaluation program
        matched = Counter(item for digest in digests & required.keys() for item in required[digest])
        rows += [(document_id, item, "exact", 1.0) for item, count in matched.items() if count == needed[item]]
    return rows


def index_rare_ngrams(pool: ProcessPoolExecutor, ngrams: dict[str, set[int]], documents: dict[str, list[pl.DataFrame]],
                      rule: str) -> tuple[dict[str, int], dict[int, list[str]]]:
    """Map each rare n-gram to the evaluation programs that contain it."""
    min_rare = {"asm": 20, "c": 10}
    frequency, units, universe = Counter(), 0, frozenset().union(*ngrams.values())
    for frames in documents.values():
        fraction = min(1.0, 100_000 / sum(frame.height for frame in frames))
        sample = [text for frame in frames for text in frame[rule].sample(fraction=fraction, seed=0)]
        for counts, seen in pool.map(partial(count_frequency, ngrams=universe, rule=rule), itertools.batched(sample, 20_000)):
            frequency.update(counts)
            units += seen
    # N-grams in more than 0.1% of the units are boilerplate, so sharing them does not show a copy
    common = {ngram for ngram, count in frequency.items() if count > 0.001 * units}
    sizes, index = {}, {}
    for key, key_ngrams in ngrams.items():
        rare = key_ngrams - common
        # A program with few rare n-grams would match by chance
        if len(rare) >= min_rare[rule]:
            sizes[key] = len(rare)
            for ngram in rare:
                index.setdefault(ngram, []).append(key)
    return sizes, index


def read_mbpp_source() -> pl.DataFrame:
    """Read the MBPP problems in C."""
    folder = download_dataset("LLM4Binary/decompile-eval", "b9271fae3c556e46948559f4176ffa6f8b4f9491", "mbpp/*.arrow")
    source = pl.concat([pl.read_ipc_stream(path) for path in sorted(folder.glob("*.arrow"))])
    return source.filter(language="c", opt="O0").sort("index").with_row_index("rank").with_columns(
        task_id=pl.format("mbpp/{}", "rank"), c=pl.concat_str("func_dep", "func", separator="\n"))


def read_humaneval_source() -> pl.DataFrame:
    """Read the C code and tests of HumanEval-C."""
    number = pl.col("file").str.extract(r"problem(\d+)/").cast(pl.Int64)
    return pl.read_parquet(download_dataset("ahmedheakl/asmbench_source", "89bca97001851c2d4bc70cfffb5c8968783bbcb8")
                           ).with_columns(task_id=pl.format("humaneval/{}", number - 1))


def read_bringup() -> pl.DataFrame:
    """Read the BringUp programs in x86."""
    return pl.read_parquet(download_dataset("ahmedheakl/gg-bench-bringup-O2", "ae6623a3f86a0d33e20d83f84f4989ea9ce61410"))


def download_gg_pairs() -> Path:
    """Download GG's training pairs."""
    return download_dataset("ahmedheakl/gg-armv8-O2-instruct", "5c98f387f25cb4e0bec390e8f1c080e4a02414de")


def read_stack() -> pl.DataFrame:
    """Read the C files of The Stack that GG trained on."""
    folders = [
        download_dataset("ahmedheakl/the_stack_data_c_0", "a67c76bc0642046546f05507aa7eac0f1a08fefc"),
        download_dataset("ahmedheakl/the_stack_data_c_1", "c06a94e036a26dec50f9d975e2839aea0dea6939"),
        download_dataset("ahmedheakl/the_stack_data_c_2", "05abbc26a6aa6d9ad3fadc4614b4ce6de6606e7f"),
    ]
    return pl.concat([pl.read_parquet(folder).select("file", c="data") for folder in folders])


def read_items() -> pl.DataFrame:
    """Read the x86 and C code of the programs to look for: the evaluation and RL tasks."""
    tasks = ["data/mbpp/dev.jsonl", "data/benchmarks/humaneval.jsonl", "data/codenet/val.jsonl", "data/codenet/test.jsonl",
             "data/mbpp/train.jsonl", "data/codenet/train.jsonl"]
    bringup = read_bringup().select(
        item_id=pl.format("bringup/{}", pl.col("file").str.strip_suffix(".s")), asm="x86")
    bringup_c = pl.DataFrame(
        [{"item_id": f"bringup/{folder.name}",
          "c": "\n".join(path.read_text(errors="replace") for path in sorted(folder.glob("*.c")))}
         for folder in Path("gg/eval/bringup-bench").iterdir() if any(folder.glob("*.c"))])
    sources = pl.concat([
        read_humaneval_source().select(item_id="task_id", c="code"),
        read_mbpp_source().select(item_id="task_id", c="c"),
        pl.read_parquet("data/codenet/solutions.parquet").select(
            item_id=pl.format("codenet/{}/{}", "problem_id", "solution_id"), c="c"),
        bringup_c,
    ])
    items = pl.concat([*(pl.read_ndjson(path).select(item_id="task_id", asm=extract_x86()) for path in tasks), bringup])
    return items.join(sources, on="item_id", how="left", validate="1:1")


def read_codeforces_items() -> pl.DataFrame:
    """Read the x86 and C code of the Codeforces programs to look for."""
    return pl.read_ndjson("data/codeforces/candidates.jsonl").select(item_id="task_id", asm=extract_x86(), c="c")


def read_documents() -> list[dict[str, list[pl.DataFrame]]]:
    """Read the training documents to search, first as x86 and then as C."""
    gg_files = [pl.read_parquet(path, columns=["file", "x86"]).select(document_id="file", asm="x86")
                for path in sorted(download_gg_pairs().glob("*.parquet"))]
    gg = pl.concat(gg_files)
    mbpp = pl.read_ndjson("data/mbpp/train.jsonl").select(document_id="task_id", asm=extract_x86()).join(
        read_mbpp_source().select("c", document_id="task_id"), on="document_id", validate="1:1")
    solutions = pl.read_parquet("data/codenet/solutions.parquet").filter(pl.col("split").is_in(["sft_only", "train"]))
    codenet = solutions.join(pl.read_parquet("data/codenet/built/part-*.parquet"), on="solution_id", validate="1:1"
                             ).drop_nulls("x86").select(
        document_id=pl.format("codenet/{}/{}", "problem_id", "solution_id"), asm="x86", c="c")
    sources = {"stack": read_stack(), "anghabench": pl.read_parquet("data/decontam/anghabench.parquet")}
    gg_c = {name: [frame.select(document_id="file", c="c").join(gg, on="document_id", how="semi")]
            for name, frame in sources.items()}
    if missing := gg.height - sum(frame.height for [frame] in gg_c.values()):
        raise ValueError(f"{missing} GG documents have no C source or more than one")
    return [{"gg": gg_files, "codenet": [codenet.select("document_id", "asm")], "mbpp": [mbpp.select("document_id", "asm")]},
            {**gg_c, "codenet": [codenet.select("document_id", "c")], "mbpp": [mbpp.select("document_id", "c")]}]


def read_planted() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the planted programs and their edited copies, without edits that left the assembly unchanged."""
    planted = pl.read_parquet("data/decontam/planted.parquet").drop_nulls("asm")
    originals = planted.filter(variant="exact").filter(pl.col("asm").map_elements(
        lambda asm: any(count >= 5 for count, _ in split_functions(asm).values()),
        return_dtype=pl.Boolean))
    copies = planted.join(originals.select("base", original="asm"), on="base").filter(
        (pl.col("variant") == "exact") | (pl.col("asm") != pl.col("original")))
    return (originals.select(item_id=pl.format("planted/{}", "base"), asm="asm", c="c"),
            copies.select(document_id=pl.format("planted/{}/{}", "base", "variant"), asm="asm", c="c"))


def check_recall(pairs: pl.DataFrame, items: list[str], copies: pl.DataFrame) -> None:
    """Stop if the search misses a program's own text or too many of the planted copies."""
    found = set(pairs.filter(pl.col("rule") == "exact", pl.col("document_id") == pl.format("self/{}", "item_id"))["item_id"])
    if missing := set(items) - found:
        raise ValueError(f"{len(missing)} items did not find themselves: {sorted(missing)[:10]}")
    base = pl.col("document_id").str.extract(r"^(planted/.*)/[^/]+$", 1)
    flagged = pairs.filter("drop", base == pl.col("item_id"))["document_id"]
    kind = pl.col("document_id").str.extract(r"/([^/]+)$", 1)
    recall = copies.group_by(
        domain=pl.col("document_id").str.extract(r"^planted/([^/]+)/", 1),
        kind=kind.str.replace(r"^(?:const|insert|delete)_", "edit_"),
    ).agg(recall=pl.col("document_id").is_in(flagged.implode()).mean(), copies=pl.len()).sort("domain", "kind")
    print(f"recall of planted copies: {recall.to_dicts()}")
    required = pl.DataFrame({"kind": ["exact", "rename", "edit_0.05", "edit_0.1", "edit_0.2"],
                             "required": [0.94, 0.9, 0.85, 0.85, 0.65]})
    if (failed := recall.join(required, on="kind").filter(pl.col("recall") < pl.col("required"))).height:
        raise ValueError(f"recall of planted copies is too low: {failed.to_dicts()}")


def find_copies(read_real_items: Callable[[], pl.DataFrame], output: str, workers: int) -> None:
    """Compare every training document with every evaluation program and write the pairs that overlap."""
    real = read_real_items()
    planted_items, planted_copies = read_planted()
    items = pl.concat([real, planted_items])
    if items.null_count().sum_horizontal().item() or items["item_id"].is_duplicated().any():
        raise ValueError("items need a unique id, x86 assembly and C")
    ngrams, required, needed = {"asm": {}, "c": {}}, {}, Counter()
    for item, asm, code in items.iter_rows():
        functions = split_functions(asm)
        # Short functions look alike, so n-grams need 30 instructions and exact matches need 5
        ngrams["asm"] |= {f"{item}::{name}": hash_ngrams(tokens) for name, (instructions, tokens) in functions.items()
                          if instructions >= 30}
        ngrams["c"][item] = hash_ngrams(tokenize_c(code))
        for digest in {hash_tokens(tokens) for instructions, tokens in functions.values()
                       if instructions >= 5}:
            required.setdefault(digest, []).append(item)
            needed[item] += 1
    # Search the planted copies and the evaluation programs themselves too, to check that they are found
    checks = pl.concat([planted_copies, real.select("asm", "c", document_id=pl.format("self/{}", "item_id"))
                        .select("document_id", "asm", "c")])
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for rule, documents in zip(["asm", "c"], read_documents()):
            sizes, index = index_rare_ngrams(
                pool, ngrams[rule], {name: frames for name, frames in documents.items() if name != "mbpp"}, rule)
            exact = {"required": required, "needed": dict(needed)} if rule == "asm" else {"required": {}, "needed": {}}
            scan = partial(find_overlaps, index=index, sizes=sizes, rule=rule, **exact)
            for frame in [*itertools.chain(*documents.values()), checks.select("document_id", rule)]:
                rows += [row for found in pool.map(scan, itertools.batched(frame.rows(), 20_000)) for row in found]
            print(f"scanned {rule} of {', '.join(documents)}: {len(rows)} pairs", flush=True)
    pairs = pl.DataFrame(rows, schema=["document_id", "item_id", "rule", "score"], orient="row").with_columns(
        drop=pl.col("score") >= pl.col("rule").replace_strict({"asm": 0.5, "c": 0.33, "exact": 1.0}))
    check_recall(pairs, [item for item in real["item_id"] if needed[item]], planted_copies)
    write_rows(pairs.filter(~pl.col("document_id").str.contains("^(?:self|planted)/"),
                            ~pl.col("item_id").str.starts_with("planted/")), output)


def download_anghabench() -> None:
    """Download the C files of AnghaBench, the other source of GG's training pairs."""
    url = "https://codeload.github.com/brenocfg/AnghaBench/tar.gz/d8034ac8562b8c978376008f4b33df01b8887b19"
    with urllib.request.urlopen(url) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        files = [{"file": f"AnghaBench/{member.name.split('/', 1)[1]}",
                  "c": archive.extractfile(member).read().decode(errors="replace")}
                 for member in archive if member.isfile() and member.name.endswith(".c")]
    write_rows(pl.DataFrame(files), "data/decontam/anghabench.parquet")


def find_next_code(tokens: list, i: int) -> int | None:
    """Find the next token after `i` that is not whitespace."""
    return next((j for j in range(i + 1, len(tokens)) if tokens[j][1].strip()), None)


def rename_symbols(tokens: list) -> list:
    """Rename the functions that the file defines, except `main`, and its global variables."""
    names, brace, paren = set(), 0, 0
    for i, (kind, value) in enumerate(tokens):
        brace += (value == "{") - (value == "}")
        paren += (value == "(") - (value == ")")
        following = find_next_code(tokens, i)
        if following is None or kind not in Name:
            continue
        if kind in Name.Function and value != "main":
            depth, closing = 0, following
            while closing < len(tokens):
                depth += (tokens[closing][1] == "(") - (tokens[closing][1] == ")")
                if depth == 0:
                    break
                closing += 1
            body = find_next_code(tokens, closing) if closing < len(tokens) else None
            if body is not None and tokens[body][1] == "{":
                names.add(value)
        elif brace == 0 and paren == 0 and tokens[following][1] in ("=", "[", ";", ","):
            names.add(value)
    return [(kind, f"{value}_zq" if kind in Name and value in names else value) for kind, value in tokens]


def change_constants(tokens: list, rng: random.Random, rate: float) -> list:
    """Add 1 to a random share of the integer constants."""
    return [(kind, str(int(value) + 1) if kind in Literal.Number.Integer and value.isdigit() and rng.random() < rate
             else value) for kind, value in tokens]


def find_statement_ends(tokens: list) -> list[int]:
    """Find the semicolons that end a statement inside a function."""
    found, brace, paren = [], 0, 0
    for i, (_, value) in enumerate(tokens):
        brace += (value == "{") - (value == "}")
        paren += (value == "(") - (value == ")")
        if value == ";" and paren == 0 and brace >= 1:
            found.append(i)
    return found


def insert_statements(tokens: list, rng: random.Random, rate: float) -> list:
    """Insert an extra statement after a random share of the statements."""
    chosen = {i for i in find_statement_ends(tokens) if rng.random() < rate}
    edited = [(Text, "static volatile int ggv;\n")]
    for i, token in enumerate(tokens):
        edited.append(token)
        if i in chosen:
            edited.append((Text, " ggv++;"))
    return edited


def delete_statements(tokens: list, rng: random.Random, rate: float) -> list:
    """Delete a random share of the simple statements."""
    removed: set[int] = set()
    previous = -1
    for end in find_statement_ends(tokens):
        start = max((j for j in range(previous + 1, end) if tokens[j][1] in ("{", "}")), default=previous) + 1
        first = find_next_code(tokens, start - 1)
        previous = end
        if (first is None or first >= end or tokens[first][0] in Keyword
                or any(tokens[j][1] in ("{", "}") for j in range(first, end))):
            continue
        if rng.random() < rate:
            removed.update(range(first, end + 1))
    return [token for i, token in enumerate(tokens) if i not in removed]


def widen_types(tokens: list) -> list:
    """Change `int` to `long`, except in the return type of `main`."""
    edited = []
    for i, (kind, value) in enumerate(tokens):
        following = find_next_code(tokens, i)
        is_main_type = following is not None and tokens[following][1] == "main"
        edited.append((kind, "long" if value == "int" and kind in Keyword and not is_main_type else value))
    return edited


def build_variants(code: str, seed: str) -> dict[str, tuple[str, str]]:
    """Make edited copies of a program. Each one comes with the optimization flag to compile it with."""
    tokens = list(CLexer().get_tokens(code))
    make_rng = lambda name: random.Random(hashlib.sha256(f"{seed}/{name}".encode()).digest())
    join_text = lambda edited: "".join(value for _, value in edited)
    variants = {"exact": (code, "-O2"), "rename": (join_text(rename_symbols(tokens)), "-O2"),
                "retype": (join_text(widen_types(tokens)), "-O2"), "flag_O1": (code, "-O1"), "flag_O3": (code, "-O3"),
                "flag_Os": (code, "-Os")}
    for rate in [0.05, 0.1, 0.2, 0.4]:
        variants[f"const_{rate}"] = (join_text(change_constants(tokens, make_rng(f"c{rate}"), rate)), "-O2")
        variants[f"insert_{rate}"] = (join_text(insert_statements(tokens, make_rng(f"i{rate}"), rate)), "-O2")
        variants[f"delete_{rate}"] = (join_text(delete_statements(tokens, make_rng(f"d{rate}"), rate)), "-O2")
    return variants


def compile_copy(row: dict) -> dict:
    """Compile one planted copy to x86."""
    row["asm"] = compile_c(row["c"], "x86", row["flag"])
    return row


def plant(workers: int) -> None:
    """Make edited copies of 240 training programs per source, to measure how many the search finds."""
    programs, seed = 240, 20261109
    train_ids = pl.read_ndjson("data/mbpp/train.jsonl")["task_id"]
    sources = {
        "contest": pl.read_parquet("data/codenet/solutions.parquet").filter(pl.col("split").is_in(["sft_only", "train"]))
        .select("c", name="solution_id"),
        "short": read_mbpp_source().filter(pl.col("task_id").is_in(train_ids.implode())).select("c", name="task_id"),
        "repo": read_stack().select("c", name="file"),
    }
    rows = [{"base": f"{domain}/{name}", "variant": variant, "flag": flag, "c": edited}
            for domain, frame in sources.items()
            for code, name in frame.sample(programs, seed=seed, shuffle=True).iter_rows()
            for variant, (edited, flag) in build_variants(code, f"{seed}/{domain}/{name}").items()]
    with ProcessPoolExecutor(workers) as pool:
        write_rows(pl.DataFrame(list(pool.map(compile_copy, rows, chunksize=32))), "data/decontam/planted.parquet")
