"""Access to the library of simulators, a separate repository: the folder given by ON_SIMULATORS, else the one next to article-rag, else the
installed package."""
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from dotenv import load_dotenv

ROOT = Path(__file__).parents[2]


class SimulatorNotFound(RuntimeError):
    """The message tells the user what to do."""


def load(name: str) -> ModuleType:
    """A simulator by the name of its module, for example hplane."""
    load_dotenv(ROOT / ".env")
    given = os.environ.get("ON_SIMULATORS")
    folder = (ROOT / (given or "../on-simulators")).resolve()
    module = folder / "src" / "on_simulators" / f"{name}.py"
    if not module.is_file():
        if not given and importlib.util.find_spec("on_simulators"):
            return importlib.import_module(f"on_simulators.{name}")
        raise SimulatorNotFound(
            f"Simulator {name} not found: no file {module}\n"
            "Install it with `uv sync`, put the on-simulators repository next to article-rag or give its path in .env: ON_SIMULATORS=...")
    if str(folder / "src") not in sys.path:
        sys.path.insert(0, str(folder / "src"))
    try:
        return importlib.import_module(f"on_simulators.{name}")
    except ImportError as e:
        raise SimulatorNotFound(f"Simulator {name} is there but does not load: {e}\nFile: {module}") from e
