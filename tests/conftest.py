import importlib.util
import pathlib
import sys

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"


def load_script(name: str):
    """Import a numbered script (`02_vectorize`): its name is not a valid module name."""
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_script(monkeypatch, tmp_path):
    """Run a script's main() with command-line arguments, from an empty working directory."""
    monkeypatch.chdir(tmp_path)

    def _run(name: str, *args, module=None):
        module = module or load_script(name)
        monkeypatch.setattr(sys, "argv", [f"{name}.py", *map(str, args)])
        module.main()
        return module

    return _run
