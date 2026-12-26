"""S21 of a card circuit by nodal analysis. Reads only the root of the card: ports and circuit."""
import numpy as np

from .device import DeviceFacts


def s21(facts: DeviceFacts, freq_hz, source: str = "in", load: str = "out") -> np.ndarray:
    """Lossless L, C and ideal R between any nodes. Other elements are not supported yet."""
    circuit, ports = facts.circuit, {p.name: p for p in facts.ports}
    if circuit.completeness != "full":
        raise ValueError(f"the circuit is {circuit.completeness}, not full")
    a, b = ports[source], ports[load]
    if not (a.ohm and b.ohm and a.node and b.node) or a.node_minus != "0" or b.node_minus != "0":
        raise ValueError("both ports need an impedance, a node and a common ground")
    names = sorted({n for e in circuit.elements for n in e.nodes} - {"0"})
    index = {n: i for i, n in enumerate(names)}
    w = 2 * np.pi * np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(w <= 0):
        raise ValueError("frequency must be positive")
    y = np.zeros((w.size, len(names), len(names)), complex)

    def add(p: str, q: str, value) -> None:
        for m, n, sign in ((p, p, 1), (q, q, 1), (p, q, -1), (q, p, -1)):
            if m != "0" and n != "0":
                y[:, index[m], index[n]] += sign * value

    for e in circuit.elements:
        if e.kind == "L":
            add(*e.nodes, 1 / (1j * w * e["L"]))
        elif e.kind == "C":
            add(*e.nodes, 1j * w * e["C"])
        elif e.kind == "R":
            add(*e.nodes, 1 / e["R"])
        else:
            raise ValueError(f"{e.name}: {e.kind} cannot be calculated yet")
    add(a.node, "0", 1 / a.ohm)
    add(b.node, "0", 1 / b.ohm)
    current = np.zeros((w.size, len(names), 1), complex)
    current[:, index[a.node]] = 1  # 1 A into the source port, the same as an open voltage of a.ohm volts
    v = np.linalg.solve(y, current)[:, index[b.node], 0]
    return 2 * v / np.sqrt(a.ohm * b.ohm)
