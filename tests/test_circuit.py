"""From the card to the calculation. The calculation itself is tested in on-simulators, tests/test_nodal.py."""
import numpy as np
import pytest

from article_rag.circuit import s21, s_parameters
from article_rag.device import Circuit, DeviceFacts, Element, Param, Port, problems

F0 = 2e9
F = np.linspace(0.31e9, 5.03e9, 48)


def part(name, kind, nodes, **params):
    return Element(name=name, kind=kind, nodes=nodes, params=[Param(name=k, value=v) for k, v in params.items()])


def device(*elements, rs=50, rl=50):
    ports = [Port(name="in", ohm=rs, node="a"), Port(name="out", ohm=rl, node="z")]
    return DeviceFacts(name="x", ports=ports, circuit=Circuit(completeness="full", elements=list(elements)))


def test_card_with_a_stub_against_the_formula():
    facts = device(part("O1", "open_stub", ["a"], z0=40, deg=45, f=F0), part("R1", "R", ["a", "z"], R=20), rl=75)
    assert problems(facts) == []
    y = 1j * np.tan(np.radians(45) * F / F0) / 40
    assert np.allclose(s21(facts, F), 2 * np.sqrt(50 * 75) / (75 + 20 + (75 + 20) * 50 * y + 50))


def test_line_without_length_or_impedance_is_reported():
    facts = device(part("T1", "line", ["a", "z"], z0=-50, deg=90, f=F0))
    assert "main: T1 is not positive" in problems(facts)


def test_port_without_an_impedance_gets_50_ohm():
    parts = [part("L1", "L", ["a", "z"], L=5e-9), part("C1", "C", ["z", "0"], C=2e-12)]
    assert np.allclose(s21(device(*parts, rs=None, rl=None), F), s21(device(*parts), F))
    facts = device(*parts, rs=None)
    facts.ports[0].node_minus = "0x"  # a balanced port: 50 ohm per conductor
    facts.circuit.elements.append(part("R1", "R", ["0x", "0"], R=1e-6))
    assert np.allclose(s21(facts, F), s21(device(*parts, rs=100), F), atol=1e-6)


def test_other_signal_ports_are_terminated_and_a_control_pin_is_not():
    """A plain junction of three 50 ohm lines: every port sees 25 ohm."""
    facts = device(part("R1", "R", ["a", "z"], R=1e-6), part("R2", "R", ["a", "c"], R=1e-6))
    facts.ports.append(Port(name="third", node="c"))
    s11, through = s_parameters(facts, F)
    assert np.allclose(s11, -1 / 3) and np.allclose(through, 2 / 3)
    facts.ports[-1].role = "control"
    assert np.allclose(s21(facts, F), 1)


def test_what_cannot_be_calculated():
    facts = device(part("R1", "R", ["a", "z"], R=1))
    facts.circuit.completeness = "partial"
    with pytest.raises(ValueError, match="partial"):
        s21(facts, F)
    facts.circuit.completeness, facts.ports[1].node = "full", None
    with pytest.raises(ValueError, match="need a node"):
        s21(facts, F)
