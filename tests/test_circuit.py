import numpy as np
import pytest

from article_rag.circuit import s21
from article_rag.device import Circuit, DeviceFacts, Element, Param, Port, problems

F0 = 2e9
F = np.linspace(0.31e9, 5.03e9, 48)  # no line is exactly half a wave: there the formulas below divide by zero


def part(name, kind, nodes, **params):
    return Element(name=name, kind=kind, nodes=nodes, params=[Param(name=k, value=v) for k, v in params.items()])


def device(*elements, rs=50, rl=50):
    ports = [Port(name="in", ohm=rs, node="a"), Port(name="out", ohm=rl, node="z")]
    return DeviceFacts(name="x", ports=ports, circuit=Circuit(completeness="full", elements=list(elements)))


def chain(matrices):
    total = matrices[0]
    for m in matrices[1:]:
        total = total @ m
    a, b, c, d = total[:, 0, 0], total[:, 0, 1], total[:, 1, 0], total[:, 1, 1]
    return a, b, c, d


def line_abcd(z0, deg, q=np.inf):
    g = np.radians(deg) * F / F0 * (1j + 1 / (2 * q))
    return np.array([[np.cosh(g), z0 * np.sinh(g)], [np.sinh(g) / z0, np.cosh(g)]]).transpose(2, 0, 1)


def shunt_abcd(y):
    return np.array([[np.ones_like(y), 0 * y], [y, np.ones_like(y)]]).transpose(2, 0, 1)


@pytest.mark.parametrize("q", [np.inf, 80])
def test_lines_and_stubs_against_a_chain_of_two_ports(q):
    facts = device(part("T1", "line", ["a", "b"], z0=70, deg=60, f=F0), part("O1", "open_stub", ["b"], z0=40, deg=45, f=F0),
                   part("T2", "line", ["b", "z"], z0=30, deg=110, f=F0), part("S1", "short_stub", ["z"], z0=25, deg=90, f=F0),
                   rl=75)
    assert problems(facts) == []
    g = lambda deg: np.radians(deg) * F / F0 * (1j + 1 / (2 * q))
    a, b, c, d = chain([line_abcd(70, 60, q), shunt_abcd(np.tanh(g(45)) / 40), line_abcd(30, 110, q),
                        shunt_abcd(1 / np.tanh(g(90)) / 25)])
    want = 2 * np.sqrt(50 * 75) / (a * 75 + b + c * 50 * 75 + d * 50)
    assert np.allclose(s21(facts, F, line_q=None if q == np.inf else q), want)


def test_half_wave_line_is_transparent():
    facts = device(part("T1", "line", ["a", "z"], z0=12, deg=180, f=F0))
    assert s21(facts, F0)[0] == pytest.approx(-1)


def test_coupled_section_with_two_open_ends_against_its_impedance_matrix():
    ze, zo, te, to = 90, 40, np.radians(88) * F / F0, np.radians(80) * F / F0
    facts = device(part("S1", "coupled_lines", ["a", "free1", "free2", "z"], z0e=ze, z0o=zo, deg=88, deg_o=80, f=F0))
    z11 = -0.5j * (ze / np.tan(te) + zo / np.tan(to))
    z21 = -0.5j * (ze / np.sin(te) - zo / np.sin(to))
    assert np.allclose(s21(facts, F), 2 * 50 * z21 / ((z11 + 50) ** 2 - z21**2))


def test_without_deg_o_both_modes_have_the_same_length():
    nodes = ["a", "free1", "free2", "z"]
    same = [s21(device(part("S1", "coupled_lines", nodes, z0e=90, z0o=40, deg=90, f=F0, **more)), F) for more in ({}, {"deg_o": 90})]
    assert np.allclose(*same)


def test_uncoupled_pair_is_a_plain_line():
    pair = device(part("S1", "coupled_lines", ["a", "z", "0", "0"], z0e=60, z0o=60, deg=70, f=F0))
    assert np.allclose(s21(pair, F), s21(device(part("T1", "line", ["a", "z"], z0=60, deg=70, f=F0)), F))


def test_edge_coupled_filter_designed_by_inverters():
    """Impedances of arXiv 2110.04118, Table 1: four resonators, 2.58 GHz."""
    z = [(72.2092, 38.8915), (54.6432, 46.0886), (53.3393, 47.0556), (54.6435, 46.0884), (72.2092, 38.8915)]
    n = ["a", "n1", "n2", "n3", "n4", "z"]
    facts = device(*[part(f"S{i}", "coupled_lines", [n[i], f"p{i}", f"q{i}", n[i + 1]], z0e=e, z0o=o, deg=90, f=2.58e9)
                     for i, (e, o) in enumerate(z)])
    f = np.linspace(2.3e9, 2.86e9, 561)
    loss = -20 * np.log10(np.abs(s21(facts, f)))
    band = f[loss < 3]
    assert (band[0] + band[-1]) / 2 == pytest.approx(2.58e9, rel=1e-3) and loss.min() < 0.01
    lossy = -20 * np.log10(np.abs(s21(facts, f, line_q=lambda f: 200 * np.sqrt(f / 2.58e9))))
    assert lossy.min() > 1


def test_wrong_quality_factor_is_refused():
    with pytest.raises(ValueError):
        s21(device(part("T1", "line", ["a", "z"], z0=50, deg=90, f=F0)), F, line_q=0)


def test_line_without_length_or_impedance_is_reported():
    facts = device(part("T1", "line", ["a", "z"], z0=-50, deg=90, f=F0))
    assert "main: T1 is not positive" in problems(facts)
