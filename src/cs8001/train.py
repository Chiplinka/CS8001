"""Train the runs of one or more config files, one after another."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Start TRL or verl for each config, by its name. Finished runs are skipped."""
    if len(sys.argv) < 2:
        raise SystemExit("usage: cs8001-train CONFIG...")
    for argument in sys.argv[1:]:
        path = Path(argument).resolve()
        run = Path("runs", path.stem)
        done = run / "done"
        if done.exists():
            print(f"{run} is finished", flush=True)
            continue
        if run.exists():
            raise SystemExit(f"{run} holds an unfinished run: delete it to train again")
        match path.stem.split("_")[0]:
            case "sft":
                command = ["trl", "sft", "--config", path]
            case "verl":
                command = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-dir", path.parent,
                           "--config-name", path.stem]
            case _:
                command = [sys.executable, "-m", "cs8001.grpo", "--config", path]
        subprocess.run(command, check=True)
        done.touch()
