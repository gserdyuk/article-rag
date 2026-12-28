"""From the sizes of a printed filter to elements of a circuit. The lines are calculated by the simulator `planar`
from the separate repository on-simulators. Every piece is calculated on its own: coupling
between pieces that are not in one element is not in such a circuit."""
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .device import Circuit, DeviceFacts, Element, Param, Port
from .simulators import load


def element(name: str, kind: str, nodes: list[str], line, length: float, f0: float, n: int = 40) -> Element:
    """A line, a stub or a pair of coupled lines; `line` is planar.Line, all sizes in metres. The impedances and
    the electrical length are those at `f0`. `n`: panels on the width; 16 differ from 40 by less than 0.1 % and take
    a fiftieth of the time."""
    modes = load("planar").modes(line, f0, n)
    if (kind == "coupled_lines") != ("even" in modes):
        raise ValueError(f"{name}: only coupled_lines need a gap")
    if kind == "coupled_lines":
        even, odd = modes["even"], modes["odd"]
        values = {"z0e": even.z0[0], "z0o": odd.z0[0], "deg": even.degrees(length)[0], "deg_o": odd.degrees(length)[0]}
    else:
        single = modes["single"]
        values = {"z0": single.z0[0], "deg": single.degrees(length)[0]}
    return Element(name=name, kind=kind, nodes=nodes,
                   params=[Param(name=k, value=float(v)) for k, v in {**values, "f": f0}.items()])


def via(name: str, node: str, h: float, d: float) -> Element:
    """Inductance of a round via of diameter `d` that connects `node` to the ground through a substrate `h` thick.
    A stub shorted by it is a `line` to this node, not a `short_stub`."""
    return Element(name=name, kind="L", nodes=[node, "0"],
                   params=[Param(name="L", value=load("planar").via_inductance(h, d))])


def open_end(name: str, node: str, neighbour: str, line, n: int = 12) -> list[Element]:
    """Capacitances of the open end of one strip of a pair: to the ground and to the other strip. `n`: fineness; 6 is about
    6 % lower than 12 and seven times faster."""
    end = load("planar").open_end(line, n)
    return [Element(name=f"{name}{suffix}", kind="C", nodes=[node, to], params=[Param(name="C", value=value)])
            for suffix, to, value in (("g", "0", end.ground), ("m", neighbour, end.mutual)) if value > 0]


def edge_coupled(sections: Sequence[tuple[object, float]], f0: float, ohm: float = 50, ends: bool = True) -> DeviceFacts:
    """A filter of half-wave resonators, coupled along quarter-wave sections: (planar.Line with a gap, length) from
    input to output. `ends`: with the capacitances of the open ends, otherwise they are ideal."""
    elements = []
    for i, (line, length) in enumerate(sections):
        # the wave enters strip A at its start and leaves strip B at its end; the other two ends are free
        nodes = [f"n{i}", f"open{i}a", f"open{i}b", f"n{i + 1}"]
        elements.append(element(f"S{i}", "coupled_lines", nodes, line, length, f0))
        if ends:
            elements += open_end(f"C{i}a", nodes[1], nodes[3], line) + open_end(f"C{i}b", nodes[2], nodes[0], line)
    return DeviceFacts(name="edge-coupled filter", circuit=Circuit(completeness="full", elements=elements), ports=[
        Port(name="in", ohm=ohm, node="n0"), Port(name="out", ohm=ohm, node=f"n{len(sections)}")])


def quality(line, freq_hz, n: int = 40) -> np.ndarray:
    """Unloaded quality factor for `line_q` of circuit.s21; for a pair the mean loss of both modes."""
    modes = load("planar").modes(line, freq_hz, n).values()
    return len(modes) / sum(1 / m.q for m in modes)


def coupled_strips(name: str, nodes: list[str], line, widths: Sequence[float], gaps: Sequence[float], length: float) -> Element:
    """Any number of strips side by side, as in interdigital, combline and hairpin filters. `nodes`: start and end of
    strip 1, of strip 2 and so on. `line` gives the substrate and the thickness of the metal. Quasi-static."""
    if len(nodes) != 2 * len(widths):
        raise ValueError(f"{name}: every strip needs two nodes")
    if len(widths) > 9:
        raise ValueError(f"{name}: more than nine strips are not supported")
    matrices = load("planar").capacitance_matrices(line, tuple(widths), tuple(gaps))
    params = [Param(name="length", value=length)]
    for label, matrix in zip(("c", "air"), matrices):
        params += [Param(name=f"{label}{i + 1}{j + 1}", value=float(matrix[i, j]))
                   for i in range(len(widths)) for j in range(i, len(widths))]
    return Element(name=name, kind="coupled_strips", nodes=nodes, params=params)


def _between(name: str, a: str, b: str, first: float, second: float, capacitance: float) -> list[Element]:
    """Two inductances in series with a capacitance to the ground between them; zero inductance is left out."""
    def series(suffix, start, end, value):
        return Element(name=f"{name}{suffix}", kind="L", nodes=[start, end], params=[Param(name="L", value=value)])
    if first <= 0 and second <= 0:
        raise ValueError(f"{name}: without inductance both sides are one node, add the capacitance there")
    middle = a if first <= 0 else b if second <= 0 else f"{name}_mid"
    parts = [series("a", a, middle, first)] if first > 0 else []
    parts += [series("b", middle, b, second)] if second > 0 else []
    if capacitance > 0:
        parts.append(Element(name=f"{name}c", kind="C", nodes=[middle, "0"], params=[Param(name="C", value=capacitance)]))
    return parts


def step(name: str, a: str, b: str, line, other_w: float, n: int = 12) -> list[Element]:
    """A step in width between node `a` on a strip like `line` and node `b` on a strip `other_w` wide. `n`: fineness."""
    planar = load("planar")
    joint = planar.step(line, other_w, n)
    # each side gets a part of the inductance, in proportion to that of its line
    own, other = (float(m.z0[0] * np.sqrt(m.er_eff[0])) for m in (
        planar.modes(replace(line, w=w, tan_d=0.0, sigma=None), 1e6)["single"] for w in (line.w, other_w)))
    return _between(name, a, b, joint.inductance * own / (own + other), joint.inductance * other / (own + other),
                    joint.capacitance)


def bend(name: str, a: str, b: str, line, mitred: bool = False) -> list[Element]:
    """A right-angle bend between nodes `a` and `b`; the lines end where the corner square begins."""
    corner = load("planar").bend(line, mitred)
    return _between(name, a, b, corner.inductance, corner.inductance, corner.capacitance)
