"""S-parameters of a card circuit by nodal analysis. Reads only the root of the card: ports and circuit.

Transmission lines are kept as equations between the voltages and currents of their ends. Unlike an admittance
matrix this has no infinite values, also for a line of exactly half a wave."""
from collections.abc import Callable

import numpy as np

from .device import DeviceFacts, Element, Port

LINES = ("line", "open_stub", "short_stub", "coupled_lines", "coupled_strips")
C0 = 299792458.0
USUAL_OHM = 50.0  # taken when the article does not state the impedance of a port; per conductor of a balanced port

TINY = 1e-10  # leak and winding resistance against the port impedance: far below any real loss


def port_ohm(port: Port) -> float:
    return port.ohm or USUAL_OHM * (1 if port.node_minus == "0" else 2)


def _modes(e: Element):
    """Conductors (start, end), shapes of the voltages and of the currents as columns, impedance and electrical length
    of every mode, frequency of this length. The transposed shapes of the currents invert those of the voltages."""
    given = {p.name: p.value for p in e.params}
    if e.kind == "coupled_lines":  # equal strips: the even and the odd mode do not exchange power
        a, a_end, b, b_end = e.nodes
        shapes = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
        return ([(a, a_end), (b, b_end)], shapes, shapes, [e["z0e"], e["z0o"]],
                [e["deg"], given.get("deg_o", e["deg"])], e["f"])
    if e.kind == "coupled_strips":
        count = len(e.nodes) // 2
        c, air = (np.array([[given[f"{name}{min(i, j) + 1}{max(i, j) + 1}"] for j in range(count)] for i in range(count)])
                  for name in ("c", "air"))
        root = np.linalg.cholesky(air)
        inverse = np.linalg.inv(root)
        er_eff, turned = np.linalg.eigh(inverse @ c @ inverse.T)
        slowness = np.sqrt(er_eff) / C0  # s/m
        return (list(zip(e.nodes[::2], e.nodes[1::2])), inverse.T @ turned, root @ turned, 1 / (C0 * np.sqrt(er_eff)),
                360e9 * e["length"] * slowness, 1e9)
    # the free end of an open stub is a node of its own; the name cannot clash with a node of the card
    end = {"line": e.nodes[-1], "open_stub": f"\0{e.name}", "short_stub": "0"}[e.kind]
    return [(e.nodes[0], end)], np.eye(1), np.eye(1), [e["z0"]], [e["deg"]], e["f"]


def s21(facts: DeviceFacts, freq_hz, source: str = "in", load: str = "out",
        line_q: float | Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    return s_parameters(facts, freq_hz, source, load, line_q)[1]


def s_parameters(facts: DeviceFacts, freq_hz, source: str = "in", load: str = "out",
                 line_q: float | Callable[[np.ndarray], np.ndarray] | None = None, *,
                 coil_q: float | None = None, capacitor_q: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(S11, S21). L, C, R, ideal transformers, transmission lines, stubs and coupled lines between any nodes.
    A port without a stated impedance gets the usual one, see `port_ohm`. All other signal ports are terminated. Without `line_q`
    the lines have no loss; `line_q` is their unloaded quality factor, a number or a function of frequency.
    `coil_q` and `capacitor_q` are the same for coils and capacitors, constant over frequency.
    The electrical length grows in proportion to frequency."""
    circuit, ports = facts.circuit, {p.name: p for p in facts.ports}
    if circuit.completeness != "full":
        raise ValueError(f"the circuit is {circuit.completeness}, not full")
    a, b = ports[source], ports[load]
    if not (a.node and b.node):
        raise ValueError("both ports need a node")
    ohm_a, ohm_b = port_ohm(a), port_ohm(b)
    freq = np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(freq <= 0):
        raise ValueError("frequency must be positive")
    w = 2 * np.pi * freq
    lines = {e.name: _modes(e) for e in circuit.elements if e.kind in LINES}
    ends = {n for conductors, *_ in lines.values() for pair in conductors for n in pair}
    names = sorted(({n for e in circuit.elements for n in e.nodes} | ends) - {"0"})
    index = {n: i for i, n in enumerate(names)}
    transformers = [e for e in circuit.elements if e.kind == "transformer"]
    size = len(names) + sum(2 * len(conductors) for conductors, *_ in lines.values()) + len(transformers)
    y = np.zeros((w.size, size, size), complex)

    if any(e.kind == "transformer" for e in circuit.elements):  # a part behind transformers may float: tie it to the ground
        y[:, range(len(names)), range(len(names))] += TINY / ohm_a

    def add(p: str, q: str, value) -> None:
        for m, n, sign in ((p, p, 1), (q, q, 1), (p, q, -1), (q, p, -1)):
            if m != "0" and n != "0":
                y[:, index[m], index[n]] += sign * value

    def add_line(row: int, conductors, volts, amps, z0, degrees, f0: float) -> None:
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
        cosh = np.einsum("ik,fk,jk->fij", volts, np.cosh(gamma), amps)
        series = np.einsum("ik,fk,jk->fij", volts, z * np.sinh(gamma), volts)
        shunt = np.einsum("ik,fk,jk->fij", amps, np.sinh(gamma) / z, amps)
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
                y[:, out, row + count + j] -= cosh[:, j, i]
                if far != "0":
                    y[:, into, index[far]] -= cosh[:, i, j]
                    y[:, out, index[far]] -= shunt[:, i, j]

    row = len(names)
    for e in circuit.elements:
        if e.kind == "L":
            add(*e.nodes, 1 / (1j * w * e["L"] + (w * abs(e["L"]) / coil_q if coil_q else 0)))
        elif e.kind == "C":
            add(*e.nodes, 1j * w * e["C"] + (w * abs(e["C"]) / capacitor_q if capacitor_q else 0))
        elif e.kind == "R":
            add(*e.nodes, 1 / e["R"])
        elif e.kind in LINES:
            add_line(row, *lines[e.name])
            row += 2 * len(lines[e.name][0])
        elif e.kind == "transformer":  # the unknown is the current into the primary; V1 = n V2, I2 = -n I1
            for node, turns in zip(e.nodes, (1, -1, -e["n"], e["n"])):
                if node != "0":
                    y[:, index[node], row] += turns
                    y[:, row, index[node]] += turns
            # a loop of ideal windings would leave its current undefined and the matrix singular
            y[:, row, row] -= TINY * ohm_a
            row += 1
        else:
            raise ValueError(f"{e.name}: {e.kind} cannot be calculated yet")
    for p in facts.ports:  # the other signal ports are matched too
        if p in (a, b) or p.role == "signal" and p.node:
            add(p.node, p.node_minus, 1 / port_ohm(p))
    current = np.zeros((w.size, size, 1), complex)
    current[:, index[a.node]] = 1  # 1 A into the source port, the same as an open voltage of ohm_a volts
    if a.node_minus != "0":
        current[:, index[a.node_minus]] = -1
    v = np.linalg.solve(y, current)[:, :, 0]
    v_a, v_b = (v[:, index[p.node]] - (v[:, index[p.node_minus]] if p.node_minus != "0" else 0) for p in (a, b))
    return 2 * v_a / ohm_a - 1, 2 * v_b / np.sqrt(ohm_a * ohm_b)
