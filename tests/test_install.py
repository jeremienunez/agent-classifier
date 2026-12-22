"""The declared requirements and the command line of every script."""

import ast
import re
import sys

import pytest

from .conftest import ROOT, SCRIPTS_DIR

MODULES = sorted(p.stem for p in SCRIPTS_DIR.glob("*.py"))
SCRIPTS = [name for name in MODULES if name not in ("common", "encoders")]
IMPORT_TO_PACKAGE = {"sklearn": "scikit-learn", "text_unidecode": "text-unidecode",
                     "sentence_transformers": "sentence-transformers"}


def declared_packages():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return {re.split(r"[<>=!~ ]", line, maxsplit=1)[0] for line in lines if line and not line.startswith("#")}


def required_imports(path):
    """Third-party modules imported by a script, leaving out the ones it imports inside a try block."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    optional = {id(n) for t in ast.walk(tree) if isinstance(t, ast.Try) for n in ast.walk(t)}
    found = set()
    for node in ast.walk(tree):
        if id(node) in optional:
            continue
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    local = {p.stem for p in SCRIPTS_DIR.glob("*.py")}
    return found - set(sys.stdlib_module_names) - local


@pytest.mark.parametrize("name", MODULES)
def test_every_import_is_declared(name):
    imports = {IMPORT_TO_PACKAGE.get(m, m) for m in required_imports(SCRIPTS_DIR / f"{name}.py")}
    assert imports <= declared_packages()


@pytest.mark.parametrize("name", SCRIPTS)
def test_help_runs_and_writes_nothing(name, run_script, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_script(name, "--help")
    assert exit_info.value.code == 0
    assert "usage:" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
