"""Smoke test: every ODDEA module imports cleanly (catches missing files and wrong import paths)."""

import importlib
import pkgutil

import src.oddea


def test_every_oddea_module_imports():
    names = [m.name for m in pkgutil.iter_modules(src.oddea.__path__, "src.oddea.")]
    assert len(names) >= 10
    for name in names:
        importlib.import_module(name)
