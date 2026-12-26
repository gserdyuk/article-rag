"""S21 of a card circuit by nodal analysis. Reads only the root of the card: ports and circuit.

Transmission lines are kept as equations between the voltages and currents of their ends. Unlike an admittance
matrix this has no infinite values, also for a line of exactly half a wave."""
from collections.abc import Callable

import numpy as np

from .device import DeviceFacts, Element

LINES = ("line", "open_stub", "short_stub", "coupled_lines")


def _modes(e: Element) -> tuple[list[tuple[str, str]], np.ndarray, list[float], list[float]]:
    """Conductors (start, end), mode shapes as columns, impedance and electrical length of every mode."""
    given = {p.name: p.value for p in e.params}
    if e.kind == "coupled_lines":  # equal strips: the even and the odd mode do not exchange power
        a, a_end, b, b_end = e.nodes
        shapes = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
        return [(a, a_end), (b, b_end)], shapes, [e["z0e"], e["z0o"]], [e["deg"], given.get("deg_o", e["deg"])]
    # the free end of an open stub is a node of its own; the name cannot clash with a node of the card
    end = {"line": e.nodes[-1], "open_stub": f"\0{e.name}", "short_stub": "0"}[e.kind]
    return [(e.nodes[0], end)], np.eye(1), [e["z0"]], [e["deg"]]


def s21(facts: DeviceFacts, freq_hz, source: str = "in", load: str = "out",
        line_q: float | Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """L, C and R between any nodes, transmission lines, stubs and pairs of equal coupled lines. Without `line_q`
    the lines have no loss; `line_q` is their unloaded quality factor, a number or a function of frequency.
    The electrical length grows in proportion to frequency."""
    circuit, ports = facts.circuit, {p.name: p for p in facts.ports}
    if circuit.completeness != "full":
        raise ValueError(f"the circuit is {circuit.completeness}, not full")
    a, b = ports[source], ports[load]
    if not (a.ohm and b.ohm and a.node and b.node) or a.node_minus != "0" or b.node_minus != "0":
        raise ValueError("both ports need an impedance, a node and a common ground")
    freq = np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(freq <= 0):
        raise ValueError("frequency must be positive")
    w = 2 * np.pi * freq
    lines = {e.name: _modes(e) for e in circuit.elements if e.kind in LINES}
    ends = {n for conductors, *_ in lines.values() for pair in conductors for n in pair}
    names = sorted(({n for e in circuit.elements for n in e.nodes} | ends) - {"0"})
    index = {n: i for i, n in enumerate(names)}
    size = len(names) + sum(2 * len(conductors) for conductors, *_ in lines.values())
    y = np.zeros((w.size, size, size), complex)

    def add(p: str, q: str, value) -> None:
        for m, n, sign in ((p, p, 1), (q, q, 1), (p, q, -1), (q, p, -1)):
            if m != "0" and n != "0":
                y[:, index[m], index[n]] += sign * value

    def add_line(row: int, conductors, shapes, z0, degrees, f0: float) -> None:
        """Unknowns from `row`: currents into the starts, then out of the ends, of all conductors."""
        count = len(conductors)
        theta = np.radians(degrees)[None] * freq[:, None] / f0
        gamma = 1j * theta
        if line_q is not None:
            q = np.broadcast_to(line_q(freq) if callable(line_q) else line_q, freq.shape)
            if np.any(q <= 0):
                raise ValueError("line_q must be positive")
            gamma = gamma + theta / (2 * q[:, None])
        z = np.array(z0)
        cosh = np.einsum("ik,fk,jk->fij", shapes, np.cosh(gamma), shapes)
        series = np.einsum("ik,fk,jk->fij", shapes, z * np.sinh(gamma), shapes)
        shunt = np.einsum("ik,fk,jk->fij", shapes, np.sinh(gamma) / z, shapes)
        for i, (start, end) in enumerate(conductors):
            into, out = row + i, row + count + i
            if start != "0":
                y[:, index[start], into] += 1
                y[:, into, index[start]] += 1  # V(start) = cosh V(end) + z0 sinh I(end)
            if end != "0":
                y[:, index[end], out] -= 1
            y[:, out, into] += 1  # I(start) = sinh / z0 V(end) + cosh I(end)
            for j, (_, far) in enumerate(conductors):
                y[:, into, row + count + j] -= series[:, i, j]
                y[:, out, row + count + j] -= cosh[:, i, j]
                if far != "0":
                    y[:, into, index[far]] -= cosh[:, i, j]
                    y[:, out, index[far]] -= shunt[:, i, j]

    row = len(names)
    for e in circuit.elements:
        if e.kind == "L":
            add(*e.nodes, 1 / (1j * w * e["L"]))
        elif e.kind == "C":
            add(*e.nodes, 1j * w * e["C"])
        elif e.kind == "R":
            add(*e.nodes, 1 / e["R"])
        elif e.kind in LINES:
            add_line(row, *lines[e.name], e["f"])
            row += 2 * len(lines[e.name][0])
        else:
            raise ValueError(f"{e.name}: {e.kind} cannot be calculated yet")
    add(a.node, "0", 1 / a.ohm)
    add(b.node, "0", 1 / b.ohm)
    current = np.zeros((w.size, size, 1), complex)
    current[:, index[a.node]] = 1  # 1 A into the source port, the same as an open voltage of a.ohm volts
    v = np.linalg.solve(y, current)[:, index[b.node], 0]
    return 2 * v / np.sqrt(a.ohm * b.ohm)
