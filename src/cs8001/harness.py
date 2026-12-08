"""Compile programs, run them in a sandbox and compare their output with the tests."""

import hashlib
import re
import resource
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, computed_field


linker_snapshot = re.compile(r"^A linker snapshot was created at:\n\t(/(?:private/)?tmp/a\.out-[\d-]+\.ld-snapshot(?:-\d+)?)$",
                             re.MULTILINE)


class Result(BaseModel):
    """What happened to one translation. `tests` has one letter per test: P for pass, F for fail."""

    verdict: Literal["pass", "empty", "assemble_err", "link_err", "crash", "timeout", "wrong_output", "infra_err"]
    stderr: str = ""
    tests: str = ""

    @computed_field
    @property
    def passed(self) -> bool:
        """The reward in training: 1 if every test passes, otherwise 0."""
        return self.verdict == "pass"


def compile_c(code: str, target: Literal["x86", "arm"], optimization: str = "-O2") -> str | None:
    """Compile C to x86 or ARM assembly with GG's clang commands. Return None if it does not compile."""
    target_flags = ["-target", "x86_64-apple-darwin"] if target == "x86" else ["-arch", "arm64"]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp, "code.c")
        source.write_text(code)
        try:
            finished = subprocess.run(["clang", "-S", *target_flags, optimization, source, "-o", source.with_suffix(".s")],
                                      capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return None
        return source.with_suffix(".s").read_text() if finished.returncode == 0 else None


def set_limits() -> None:
    """Limit CPU time to 5 seconds and files to 16 MB for the program that is about to run."""
    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def link(work: Path, asm: str, objects: list[Path]) -> Result | None:
    """Assemble and link a translation into `a.out`. Return the failure, or None if it worked."""
    work.joinpath("pred.s").write_text(asm + "\n")
    for failure, cmd in [
        ("assemble_err", ["clang", "-arch", "arm64", "-c", "-x", "assembler", "pred.s", "-o", "pred.o"]),
        ("link_err", ["clang", "-arch", "arm64", "-w", "pred.o", *objects, "-o", "a.out", "-lm"]),
    ]:
        try:
            p = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace", timeout=30)
        except subprocess.TimeoutExpired:
            return Result(verdict=failure, stderr="timeout")
        if p.returncode:
            # A failed link can leave a large snapshot in /tmp
            if snapshot := linker_snapshot.search(p.stderr):
                shutil.rmtree(snapshot.group(1))
            return Result(verdict=failure, stderr=p.stderr[-600:])
    return None


def execute(work: Path, stdin: str | None = None) -> subprocess.CompletedProcess | None:
    """Run `a.out` in the sandbox. Return None if it takes more than 10 seconds."""
    sandbox = Path("sandbox.sb").resolve(strict=True)
    try:
        return subprocess.run(["sandbox-exec", "-f", sandbox, "-D", f"WORKDIR={work}", "./a.out"], cwd=work, input=stdin,
                              capture_output=True, text=True, errors="replace", timeout=10, preexec_fn=set_limits)
    except subprocess.TimeoutExpired:
        return None


def normalize(text: str) -> str:
    """Remove the whitespace at the end of each line and of the text, as online judges do."""
    return "\n".join(line.rstrip() for line in text.rstrip().splitlines())


def grade(finished: subprocess.CompletedProcess | None, expected: str) -> str:
    """Grade one run: P pass, S only whitespace differs, K only letter case differs, W wrong, C crash, T timeout."""
    if finished is None or -finished.returncode == signal.SIGXCPU:
        return "T"
    if finished.returncode < 0:
        return "C"
    # Only P counts as a pass. S, K and W say how far off the output is
    printed, expected = normalize(finished.stdout), normalize(expected)
    if printed == expected:
        return "P"
    if printed.split() == expected.split():
        return "S"
    if printed.casefold().split() == expected.casefold().split():
        return "K"
    return "W"


def check_stdio(asm: str, tests: list[dict[str, str]]) -> Result:
    """Check a whole program: it must print the expected output of every test."""
    if not asm.strip():
        return Result(verdict="empty")
    outcomes, failure = "", None
    with tempfile.TemporaryDirectory(prefix="gg-run-") as tmp:
        work = Path(tmp).resolve()
        if failure := link(work, asm, []):
            return failure
        for test in tests:
            # The inputs are stored without their last newline
            p = execute(work, test["input"] + "\n")
            letter = grade(p, test["output"])
            outcomes += "P" if letter == "P" else "F"
            if letter != "P" and failure is None:
                if p is None:
                    failure = Result(verdict="timeout")
                else:
                    verdict = {"T": "timeout", "C": "crash"}.get(letter, "wrong_output")
                    failure = Result(verdict=verdict, stderr=p.stderr[-600:])
            # Every other test would probably time out too
            if letter == "T":
                break
    result = failure or Result(verdict="pass")
    return result.model_copy(update={"tests": outcomes})


def check(asm: str, driver: str) -> Result:
    """Check a single function: link it with a C test driver, which exits with 0 if every assertion holds."""
    if not asm.strip():
        return Result(verdict="empty")

    cache = Path(".cache/drivers").resolve()
    # Compile each driver only once
    driver_object = cache / f"{hashlib.sha256(driver.encode()).hexdigest()}.o"
    if not driver_object.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            Path(tmp, "src.c").write_text(driver)
            try:
                subprocess.run(["clang", "-arch", "arm64", "-w", "-c", "src.c", "-o", "src.o"], cwd=tmp, check=True,
                               capture_output=True, text=True, errors="replace", timeout=30)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                return Result(verdict="infra_err", stderr=f"{e}\n{e.stderr}"[-600:])
            Path(tmp, "src.o").replace(driver_object)

    with tempfile.TemporaryDirectory(prefix="gg-run-") as tmp:
        work = Path(tmp).resolve()
        if failure := link(work, asm, [driver_object]):
            return failure
        p = execute(work)
    if p is None:
        return Result(verdict="timeout")

    # 0: all assertions hold. Above 0: the driver reported a failure. Below 0: a signal stopped the program
    match p.returncode:
        case 0:
            verdict = "pass"
        case returncode if returncode > 0:
            verdict = "wrong_output"
        case returncode if -returncode == signal.SIGXCPU:
            verdict = "timeout"
        case _:
            verdict = "crash"
    return Result(verdict=verdict, stderr=p.stderr[-600:])
