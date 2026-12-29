import os
import subprocess
import sys

import pytest

from article_rag import simulators

SCRIPT = simulators.ROOT / "scripts/simulate_hplane.py"


def library(folder, code):
    package = folder / "src/on_simulators"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()  # without it Python prefers the real library, if that is on the path too
    (package / "broken.py").write_text(code)


def test_missing_or_broken_simulator_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv("ON_SIMULATORS", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    # another test may have loaded the real library
    for name in [m for m in sys.modules if m.startswith("on_simulators")]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(simulators.SimulatorNotFound, match="ON_SIMULATORS"):
        simulators.load("hplane")
    library(tmp_path, "import no_such_library")
    with pytest.raises(simulators.SimulatorNotFound, match="no_such_library"):
        simulators.load("broken")
    sys.modules.pop("on_simulators", None)


def test_installed_library_is_used_when_there_is_no_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ON_SIMULATORS", "")
    monkeypatch.setattr(simulators, "ROOT", tmp_path / "article-rag")
    for name in [m for m in sys.modules if m.startswith("on_simulators")]:
        monkeypatch.delitem(sys.modules, name)
    library(tmp_path / "site", "VALUE = 5")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site/src"), *sys.path])
    assert simulators.load("broken").VALUE == 5
    for name in ("on_simulators", "on_simulators.broken"):
        sys.modules.pop(name, None)


def test_script_without_the_simulator_leaves_the_cards_alone(tmp_path):
    cards = tmp_path / "cards/filters"
    cards.mkdir(parents=True)
    (cards / "x.json").write_text("not touched, not even read")
    env = os.environ | {"ON_SIMULATORS": str(tmp_path / "none"), "ARTICLE_RAG_CARDS": str(tmp_path / "cards")}
    done = subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True, encoding="utf-8", timeout=60)
    assert done.returncode == 1
    assert "not found" in done.stderr and "The cards are not changed" in done.stderr and "Traceback" not in done.stderr
    assert [p.name for p in cards.iterdir()] == ["x.json"]
