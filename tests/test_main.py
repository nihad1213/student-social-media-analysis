"""main.py and the run_all lists stay in sync with the modules on disk."""

import importlib
import pkgutil

import main as entry
import src.oddea
from src.oddea.run_all import ANALYSES as ODDEA_ANALYSES


def test_oddea_run_all_lists_every_analysis_module():
    names = {m.name.rsplit(".", 1)[1] for m in pkgutil.iter_modules(src.oddea.__path__, "src.oddea.")}
    assert set(ODDEA_ANALYSES) == names - {"data", "run_all"}
    for name in ODDEA_ANALYSES:
        assert callable(importlib.import_module(f"src.oddea.{name}").main)


def test_main_list_and_bad_step_return_codes(capsys):
    assert entry.main(["--list"]) == 0
    assert "Dhaka analyses" in capsys.readouterr().out
    assert entry.main(["nonsense"]) == 2
    assert entry.main(["data", "profile"]) == 2
