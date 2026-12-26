"""From the sizes of a printed filter to elements of a circuit. The lines are calculated by the simulator `planar`
from the separate repository on-simulators. Bends, steps and coupling between parts that are not
neighbours are not in such a circuit."""
from collections.abc import Sequence

import numpy as np

from .device import Circuit, DeviceFacts, Element, Param, Port
from .simulators import load


def element(name: str, kind: str, nodes: list[str], line, length: float, f0: float) -> Element:
    """A line, a stub or a pair of coupled lines; `line` is planar.Line, all sizes in metres. The impedances and
    the electrical length are those at `f0`."""
    modes = load("planar").modes(line, f0)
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


def open_end(name: str, node: str, neighbour: str, line) -> list[Element]:
    """Capacitances of the open end of one strip of a pair: to the ground and to the other strip."""
    end = load("planar").open_end(line)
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


def quality(line, freq_hz) -> np.ndarray:
    """Unloaded quality factor for `line_q` of circuit.s21; for a pair the mean loss of both modes."""
    modes = load("planar").modes(line, freq_hz).values()
    return len(modes) / sum(1 / m.q for m in modes)
