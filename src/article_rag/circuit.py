"""S-parameters of a card circuit. Reads only the root of the card: ports and circuit. The calculation itself is the nodal analysis of
on-simulators (`nodal`), which knows nothing about cards."""
from collections.abc import Callable

import numpy as np

from .device import DeviceFacts, Port
from .simulators import load

nodal = load("nodal")
LINES = nodal.LINES
USUAL_OHM = 50.0  # taken when the article does not state the impedance of a port; per conductor of a balanced port


def port_ohm(port: Port) -> float:
    return port.ohm or USUAL_OHM * (1 if port.node_minus == "0" else 2)


def s21(facts: DeviceFacts, freq_hz, source: str = "in", load: str = "out",
        line_q: float | Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    return s_parameters(facts, freq_hz, source, load, line_q)[1]


def s_parameters(facts: DeviceFacts, freq_hz, source: str = "in", load: str = "out",
                 line_q: float | Callable[[np.ndarray], np.ndarray] | None = None, *,
                 coil_q: float | None = None, capacitor_q: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(S11, S21). A port without a stated impedance gets the usual one, see `port_ohm`. All other signal ports are terminated.
    The quality factors are explained in `nodal.s_parameters`."""
    circuit, ports = facts.circuit, {p.name: p for p in facts.ports}
    if circuit.completeness != "full":
        raise ValueError(f"the circuit is {circuit.completeness}, not full")
    if not (ports[source].node and ports[load].node):
        raise ValueError("both ports need a node")
    elements = [nodal.Element(e.kind, e.nodes, {p.name: p.value for p in e.params}, e.name) for e in circuit.elements]
    used = [nodal.Port(p.name, port_ohm(p), p.node, p.node_minus) for p in facts.ports
            if p.node and (p.role == "signal" or p.name in (source, load))]
    return nodal.s_parameters(elements, used, freq_hz, source, load, line_q, coil_q, capacitor_q)
