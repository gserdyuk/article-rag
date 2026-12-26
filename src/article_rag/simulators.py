"""Access to the library of simulators, a separate repository. The rest of the program works without it."""
import importlib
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
    folder = (ROOT / (os.environ.get("ON_SIMULATORS") or "../on-simulators")).resolve()
    module = folder / "src" / "on_simulators" / f"{name}.py"
    if not module.is_file():
        raise SimulatorNotFound(
            f"Simulator {name} not found: no file {module}\n"
            "Put the on-simulators repository next to article-rag or give its path in .env: ON_SIMULATORS=...")
    if str(folder / "src") not in sys.path:
        sys.path.insert(0, str(folder / "src"))
    try:
        return importlib.import_module(f"on_simulators.{name}")
    except ImportError as e:
        raise SimulatorNotFound(f"Simulator {name} is there but does not load: {e}\nFile: {module}") from e
