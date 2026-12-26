import numpy as np
import pytest

from article_rag import planar, simulators
from article_rag.circuit import s21, s_parameters
from article_rag.device import Circuit, DeviceFacts, Element, Param, Port, problems

MM = 1e-3


@pytest.fixture(scope="module")
def Line():
    try:
        return simulators.load("planar").Line
    except simulators.SimulatorNotFound:
        pytest.skip("the on-simulators repository is not here")


# arXiv 2110.04118, Tables 2 and 3: width, length, gap in mm. The height of RO3003 is not stated: 0.76 is assumed
@pytest.mark.parametrize("er, h, sizes", [
    (4.3, 1.6, [(2.352, 16.528, 0.47708), (3.305, 16.073, 2.738), (3.331, 16.0557, 4.54)]),
    (3.0, 0.76, [(1.543, 19.3057, 0.28032), (1.798, 18.7772, 1.293), (1.995, 18.7625, 2.0327)])])
def test_published_edge_coupled_filter_from_its_sizes(Line, er, h, sizes):
    sections = [(Line("microstrip", w * MM, h * MM, er, s=s * MM, t=0.035 * MM), length * MM)
                for w, length, s in sizes + sizes[1::-1]]
    f = np.linspace(2.3e9, 2.86e9, 281)
    centre = {}
    for ends in (False, True):
        facts = planar.edge_coupled(sections, 2.58e9, ends=ends)
        assert problems(facts) == []
        band = f[20 * np.log10(np.abs(s21(facts, f))) > -3]
        centre[ends] = (band[0] + band[-1]) / 2
    assert centre[False] == pytest.approx(2.58e9, rel=0.01)  # the circuit simulator of the article
    assert 0.95 < centre[True] / centre[False] < 0.99  # the same as about 0.4 h of extra length at every end


def test_line_and_quality(Line):
    line = Line("stripline", 0.5 * MM, 1 * MM, 4.0, tan_d=0.01)
    e = planar.element("T1", "line", ["a", "b"], line, 299.792458 * MM / 8, 1e9)
    assert e["deg"] == pytest.approx(90, rel=1e-6) and e["z0"] == pytest.approx(50.2, rel=2e-3)
    assert planar.quality(line, [1e9, 2e9]) == pytest.approx([100, 100])


def test_shorted_stub_resonates_lower_with_a_via(Line):
    line = Line("microstrip", MM, MM, 4)
    via = planar.via("V1", "b", MM, 0.4 * MM)
    assert via.kind == "L" and via.nodes == ["b", "0"] and 0.1e-9 < via["L"] < 0.5e-9
    quarter = 41 * MM
    stub = [planar.element("T1", "line", ["a", "b"], line, quarter, 1e9), via]
    ports = [Port(name="in", ohm=50, node="a"), Port(name="out", ohm=50, node="z")]
    wire = Element(name="R1", kind="R", nodes=["a", "z"], params=[Param(name="R", value=1e-3)])
    facts = DeviceFacts(name="x", ports=ports, circuit=Circuit(completeness="full", elements=[*stub, wire]))
    f = np.linspace(0.8e9, 1.2e9, 4001)
    peak = f[np.abs(s21(facts, f)).argmax()]
    ideal = 1e9 * 90 / stub[0]["deg"]
    x = 2 * np.pi * peak * via["L"] / stub[0]["z0"]  # the via is a piece of line with the same reactance
    assert peak == pytest.approx(ideal * (1 - 2 / np.pi * np.arctan(x)), rel=1e-3) and peak < 0.995 * ideal


def test_gap_belongs_to_coupled_lines_only(Line):
    with pytest.raises(ValueError, match="gap"):
        planar.element("T1", "line", ["a", "b"], Line("microstrip", MM, MM, 4, s=MM), MM, 1e9)


def combline(Line, gap, length, c1, c2):
    """Steer, Microwave and RF Design, vol. 4, section 3.4: alumina 635 um, er = 10, strips 500 um, gold 6 um."""
    def c(name, a, b, pf):
        return Element(name=name, kind="C", nodes=[a, b], params=[Param(name="C", value=pf * 1e-12)])
    line = Line("microstrip", 0.5 * MM, 0.635 * MM, 10, t=0.006 * MM)
    strips = planar.coupled_strips("S", ["a", "0", "b", "0", "c", "0"], line, [0.5 * MM] * 3, [gap * MM] * 2, length * MM)
    return DeviceFacts(name="combline", ports=[Port(name="in", ohm=50, node="in"), Port(name="out", ohm=50, node="out")],
                       circuit=Circuit(completeness="full", elements=[
                           strips, c("C1", "a", "0", c1), c("C2", "b", "0", c2), c("C3", "c", "0", c1),
                           c("Cb1", "in", "a", 1.2217), c("Cb3", "c", "out", 1.2217)]))


# read from Figures 3-44 (a) and 3-42 of the book: centre of the band and the zero above it, GHz
@pytest.mark.parametrize("gap, length, c1, c2, centre, zero, minima", [
    (1.15, 14.55, 1.9076, 2.8748, 1.0, 1.19, 3), (0.65, 14.65, 1.6428, 2.7076, 1.04, 1.35, 3)])
def test_published_combline_filter_from_its_sizes(Line, gap, length, c1, c2, centre, zero, minima):
    facts = combline(Line, gap, length, c1, c2)
    assert problems(facts) == []
    f = np.linspace(0.7e9, 1.5e9, 1601)
    s11, s21_ = s_parameters(facts, f)
    assert np.allclose(np.abs(s11) ** 2 + np.abs(s21_) ** 2, 1)
    r, band = np.abs(s11), f[np.abs(s21_) > 0.708]
    assert (band[0] + band[-1]) / 2e9 == pytest.approx(centre, rel=0.01)
    assert np.sum((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]) & (r[1:-1] < 0.2)) == minima
    above = f > band[-1]
    assert f[above][np.abs(s21_[above]).argmin()] / 1e9 == pytest.approx(zero, rel=0.035)


def test_step_and_bend_in_a_circuit(Line):
    line = Line("microstrip", 2 * MM, MM, 4.3)
    parts = planar.step("X", "a", "b", line, 0.7 * MM)
    assert [e.kind for e in parts] == ["L", "L", "C"] and parts[0]["L"] < parts[1]["L"]  # the narrow side has more
    assert parts[0].nodes[1] == parts[1].nodes[0] == parts[2].nodes[0]
    corner = planar.bend("B", "a", "b", Line("microstrip", MM, MM, 4.3), mitred=True)
    assert [e.kind for e in corner] == ["L", "L", "C"] and corner[0]["L"] == corner[1]["L"]
    with pytest.raises(ValueError, match="one node"):
        planar.step("X", "a", "b", line, 2 * MM)


def test_strips_need_their_nodes(Line):
    with pytest.raises(ValueError, match="two nodes"):
        planar.coupled_strips("S", ["a", "b"], Line("microstrip", MM, MM, 4), [MM, MM], [MM], MM)
