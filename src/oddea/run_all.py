"""Run every ODDEA analysis in order and write all tables and figures to reports/oddea/.

Run with:  python -m src.oddea.run_all            (after python -m src.make_dataset)
           python -m src.oddea.run_all profile mediation     (only some of them)

One analysis failing does not stop the others; the list of failures is printed at the end.
"""

import importlib
import sys
import time
import traceback

ANALYSES = [
    "platforms", "time_of_day", "demographics", "app_clusters", "models", "screening", "origin_split", "interactions", "regression",
]


def main(names: list[str] | None = None) -> int:
    names = names or ANALYSES
    unknown = [n for n in names if n not in ANALYSES]
    if unknown:
        print(f"Unknown analysis: {', '.join(unknown)}. Choose from: {', '.join(ANALYSES)}")
        return 2
    failed = []
    for name in names:
        start = time.time()
        print(f"\n##### oddea.{name}", flush=True)
        try:
            importlib.import_module(f"src.oddea.{name}").main()
        except SystemExit as exc:
            failed.append((name, str(exc)))
        except Exception:
            traceback.print_exc()
            failed.append((name, "error"))
        print(f"[{name}: {time.time() - start:.0f} s]", flush=True)
    print("\n=== ODDEA run finished ===")
    if failed:
        for name, why in failed:
            print(f"FAILED: {name} ({why})")
        return 1
    print(f"All {len(names)} analyses ran.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))