"""Single entry point: run the whole project from here.

    python main.py                 data + Dhaka + ODDEA analyses (about 10 minutes)
    python main.py data            only build data/interim/*.csv from data/raw/
    python main.py dhaka           all Dhaka analyses
    python main.py dhaka profile mediation       only the named Dhaka analyses
    python main.py oddea           all ODDEA analyses
    python main.py oddea platforms regression    only the named ODDEA analyses
    python main.py test            run pytest
    python main.py check           tests, then everything (the full check before a commit)
    python main.py --list          show the steps and analysis names

Tables go to reports/<dataset>/tables/, figures to reports/<dataset>/figures/.
The exit code is 0 only when every step succeeded.
"""

import subprocess
import sys
import time

from src import config
from src.dhaka import run_all as dhaka_run
from src.make_dataset import main as make_dataset
from src.oddea import run_all as oddea_run

STEPS = ["data", "dhaka", "oddea", "test", "check"]


def step_data() -> int:
    make_dataset()
    return 0


def step_test() -> int:
    return subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=config.PROJECT_ROOT)


def _need_data() -> bool:
    missing = [p for p in (config.DHAKA_CLEAN_CSV, config.ODDEA_CLEAN_CSV) if not p.exists()]
    if missing:
        print("Missing cleaned data - building it first.")
        step_data()
    return True


def run_step(step: str, names: list[str]) -> int:
    start = time.time()
    print(f"\n==================== {step} ====================", flush=True)
    if step == "data":
        code = step_data()
    elif step == "test":
        code = step_test()
    elif step == "dhaka":
        _need_data()
        code = dhaka_run.main(names)
    elif step == "oddea":
        _need_data()
        code = oddea_run.main(names)
    else:
        raise ValueError(step)
    print(f"[{step}: {'ok' if code == 0 else 'FAILED'} in {time.time() - start:.0f} s]", flush=True)
    return code


def main(argv: list[str]) -> int:
    if "--list" in argv or "-h" in argv or "--help" in argv:
        print(__doc__)
        print("Steps:", ", ".join(STEPS))
        print("Dhaka analyses:", ", ".join(dhaka_run.ANALYSES))
        print("ODDEA analyses:", ", ".join(oddea_run.ANALYSES))
        return 0
    if not argv:
        steps, names = ["data", "dhaka", "oddea"], []
    elif argv[0] == "check":
        steps, names = ["test", "data", "dhaka", "oddea"], []
    elif argv[0] in STEPS:
        steps, names = [argv[0]], argv[1:]
    else:
        print(f"Unknown step '{argv[0]}'. Choose from: {', '.join(STEPS)} (or --list)")
        return 2
    if names and steps[0] not in ("dhaka", "oddea"):
        print(f"'{steps[0]}' takes no analysis names.")
        return 2

    results = {}
    for step in steps:
        results[step] = run_step(step, names)
        if results[step] != 0 and step in ("data", "test"):
            break
    print("\n==================== summary ====================")
    for step, code in results.items():
        print(f"{step:7s} {'ok' if code == 0 else 'FAILED'}")
    return 0 if all(c == 0 for c in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))