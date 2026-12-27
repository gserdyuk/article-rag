import numpy as np
import pytest

from article_rag import planar, simulators
from article_rag.device import Circuit, DeviceFacts, Element, Param, Port
from article_rag.optimize import (Goal, Problem, Sizes, centre, choose_tuners, optimize, optimize_sizes, retune, retune_sizes, shifted, trimmed_yield,
                                  tuned_yield, with_trimmers, yield_, yield_of_sizes)

W = 2 * np.pi


def ladder(*g, ohm=1.0):
    """Low-pass prototype, 1 ohm and 1 rad/s, that is 1 / (2 pi) hertz; begins with a shunt capacitor."""
    parts, node = [], 0
    for n, value in enumerate(g, start=1):
        kind, nodes = ("C", [f"n{node}", "0"]) if n % 2 else ("L", [f"n{node}", f"n{node + 1}"])
        node += n % 2 == 0
        parts.append(Element(name=f"{kind}{n}", kind=kind, nodes=nodes, params=[Param(name=kind, value=value)]))
    return DeviceFacts(name="x", circuit=Circuit(completeness="full", elements=parts),
                       ports=[Port(name="in", node="n0", ohm=ohm), Port(name="out", node=f"n{node}", ohm=ohm)])


def chebyshev_rejection(order, return_loss, w):
    ripple = 1 / (10 ** (return_loss / 10) - 1)
    return 10 * np.log10(1 + ripple * np.cosh(order * np.arccosh(w)) ** 2)


@pytest.mark.parametrize("order, start", [(3, (1, 2, 1)), (5, (0.6, 1.6, 2, 1.6, 0.6))])
def test_optimum_is_the_chebyshev_filter(order, start):
    """No ladder of this order rejects more for a given return loss, so the optimizer must reach it and not exceed it."""
    goals = [Goal("return_loss", 1e-3 / W, 1 / W, 20, weight=0, points=61), Goal("rejection", 2 / W, 4 / W, 0)]
    fit = optimize(ladder(*start), goals)
    best = chebyshev_rejection(order, 20, 2)
    assert best - 0.1 < fit.margin < best + 0.02


def test_symmetry_is_kept_and_only_named_parts_change():
    goals = [Goal("return_loss", 1e-3 / W, 1 / W, 15)]
    before = ladder(1, 2, 1)
    fit = optimize(before, goals)
    assert fit.changed["C1.C"][1] == pytest.approx(fit.changed["C3.C"][1]) and before.circuit.elements[0]["C"] == 1
    assert optimize(before, goals, only=["L2"]).changed.keys() == {"L2.L"}
    with pytest.raises(ValueError, match="nothing to change"):
        optimize(before, goals, only=["absent"])


def test_margin_of_a_known_filter():
    problem = Problem(ladder(1, 2, 1), [Goal("loss", 1e-3 / W, 1 / W, 4), Goal("rejection", 2 / W, 3 / W, 10)])
    assert problem.margin(problem.facts) == pytest.approx(4 - 3.0103, abs=1e-3)  # Butterworth: 3 dB at the edge


def test_yield_falls_with_the_tolerance():
    facts, goals = ladder(0.8534, 1.1039, 0.8534), [Goal("return_loss", 1e-3 / W, 1 / W, 17)]
    exact, _ = yield_(facts, goals, {"L": 1e-6, "C": 1e-6}, count=20)
    good, _ = yield_(facts, goals, {"L": 0.02, "C": 0.02}, count=200)
    poor, margins = yield_(facts, goals, {"L": 0.2, "C": 0.2}, count=200)
    assert exact == 1 and good > poor and 0 < poor < 1 and len(margins) == 200


def test_limits_of_the_values_are_kept():
    goals = [Goal("return_loss", 1e-3 / W, 1 / W, 20, weight=0), Goal("rejection", 2 / W, 4 / W, 0)]
    free, held = optimize(ladder(1, 2, 1), goals), optimize(ladder(1, 2, 1), goals, limits={"C": (0.9, 1.2)})
    assert free.changed["C1.C"][1] < 0.9 <= held.changed["C1.C"][1] + 1e-9 and held.margin < free.margin


def test_centre_raises_the_yield():
    """Checked with other random filters than those the search used, and by the full calculation."""
    # the limit of this order for 12 dB of return loss is a rejection of 16.7 dB, so there is some room
    goals, tolerance = [Goal("return_loss", 1e-3 / W, 1 / W, 12), Goal("rejection", 2 / W, 4 / W, 13)], {"L": 0.1, "C": 0.1}
    start = ladder(1, 1.2, 1)
    moved = centre(start, goals, tolerance, count=100)
    before, after = (yield_(f, goals, tolerance, 500, seed=9)[0] for f in (start, moved.facts))
    assert after > before + 0.1
    with pytest.raises(ValueError, match="no element"):
        centre(start, goals, {"z0": 0.1})


def matching_line(build_line):
    """50 ohm to 100 ohm through one line."""
    return lambda size: DeviceFacts(name="x", circuit=Circuit(completeness="full", elements=[build_line(size)]),
                                    ports=[Port(name="in", node="a", ohm=50), Port(name="out", node="b", ohm=100)])


def simple_line(size):
    return Element(name="T", kind="line", nodes=["a", "b"], params=[
        Param(name="z0", value=60 * (size["w"] / 1e-3) ** -0.5), Param(name="deg", value=80 * size["l"] / 20e-3), Param(name="f", value=1e9)])


def test_sizes_reach_the_quarter_wave_transformer():
    goals = [Goal("return_loss", 0.9e9, 1.1e9, 10)]
    model = Sizes(matching_line(simple_line), {"w": 1e-3, "l": 20e-3})
    fit = optimize_sizes(model, goals)
    assert fit.facts.circuit.elements[0]["z0"] == pytest.approx(np.sqrt(5000), rel=5e-3)
    assert fit.facts.circuit.elements[0]["deg"] == pytest.approx(90, rel=5e-3)
    assert fit.changed["w"] == pytest.approx((1e-3, 1e-3 * (60 / 70.71) ** 2), rel=0.02)
    level = fit.margin + 10 - 1
    exact, _ = yield_of_sizes(model, [Goal("return_loss", 0.9e9, 1.1e9, level)], {"w": 1e-6}, count=50)
    rough, _ = yield_of_sizes(model, [Goal("return_loss", 0.9e9, 1.1e9, level)], {"w": 4e-4}, count=200)
    assert exact == 1 and rough < 1
    held = optimize_sizes(Sizes(matching_line(simple_line), {"w": 1e-3, "l": 20e-3}), goals, limits={"w": (0.9e-3, 2e-3)})
    assert held.changed["w"][1] >= 0.9e-3 * (1 - 1e-9) and held.margin < fit.margin
    with pytest.raises(ValueError, match="outside the limits"):
        optimize_sizes(Sizes(matching_line(simple_line), {"w": 1e-3, "l": 20e-3}), goals, limits={"w": (2e-3, 3e-3)})


def test_sizes_of_a_real_stripline():
    try:
        line = simulators.load("planar").Line
    except simulators.SimulatorNotFound:
        pytest.skip("the on-simulators repository is not here")
    build = matching_line(lambda v: planar.element("T", "line", ["a", "b"], line("stripline", v["w"], 1e-3, 4.0), v["l"], 1e9))
    fit = optimize_sizes(Sizes(build, {"w": 0.5e-3, "l": 30e-3}), [Goal("return_loss", 0.9e9, 1.1e9, 10)])
    assert fit.changed["l"][1] == pytest.approx(299792458 / 1e9 / 2 / 4, rel=5e-3)  # a quarter of the wave in er = 4
    assert fit.facts.circuit.elements[0]["z0"] == pytest.approx(70.71, rel=5e-3)


def test_an_element_that_vanishes_is_reported():
    def build(size):
        return ladder(1, 2, 1) if size["w"] <= 1 else ladder(1)
    with pytest.raises(ValueError, match="must not depend"):
        Sizes(build, {"w": 1.0})


def resonators():
    """Two shunt resonators coupled by a capacitor: a bandpass filter near 1 GHz."""
    def part(kind, name, a, b, value):
        return Element(name=name, kind=kind, nodes=[a, b], params=[Param(name=kind, value=value)])
    return DeviceFacts(name="x", ports=[Port(name="in", node="in", ohm=50), Port(name="out", node="out", ohm=50)],
                       circuit=Circuit(completeness="full", elements=[
                           part("C", "Cin", "in", "a", 1.2e-12), part("L", "L1", "a", "0", 5e-9), part("C", "C1", "a", "0", 3.6e-12),
                           part("C", "C12", "a", "b", 0.5e-12), part("L", "L2", "b", "0", 5e-9), part("C", "C2", "b", "0", 3.6e-12),
                           part("C", "Cout", "b", "out", 1.2e-12)]))


BANDPASS = [Goal("return_loss", 0.96e9, 1.04e9, 12), Goal("rejection", 0.5e9, 0.7e9, 15), Goal("rejection", 1.5e9, 2e9, 10)]


def test_shifted_mask():
    hertz, percent = (shifted(BANDPASS, 0.1e9, keep) for keep in ("hertz", "percent"))
    assert (hertz[0].start, hertz[0].stop) == pytest.approx((1.06e9, 1.14e9))
    assert (percent[0].start, percent[0].stop) == pytest.approx((1.056e9, 1.144e9))
    with pytest.raises(ValueError, match="larger than the centre"):
        shifted(BANDPASS, -1e9)


def test_retuning_in_percent_is_scaling():
    """All L and C divided by the ratio of the frequencies give the same filter, so nothing may be lost."""
    start = optimize(resonators(), BANDPASS)
    assert start.margin > 0
    moved = retune(start.facts, BANDPASS, [-0.5e9, 0.02e9, 0.5e9], "percent")
    assert list(moved) == [-0.5e9, 0.02e9, 0.5e9] and all(m.margin >= start.margin - 1e-6 for m in moved.values())


def test_range_of_retuning_with_capacitors_only():
    start = optimize(resonators(), BANDPASS).facts
    moved = retune(start, BANDPASS, [0.02e9, 0.4e9], only=["C1", "C2"])
    assert moved[0.02e9].margin > 0 > moved[0.4e9].margin
    assert moved[0.02e9].changed.keys() == {"C1.C", "C2.C"} and moved[0.02e9].changed["C1.C"][1] < start.circuit.elements[2]["C"]


def test_tuning_after_manufacture():
    start, tolerance = optimize(resonators(), BANDPASS).facts, {"L": 0.1, "C": 0.1}
    before, after = tuned_yield(start, BANDPASS, tolerance, {"C1": (0.7, 1.4), "C2": (0.7, 1.4)}, count=40)
    assert (after >= before).all() and (after >= 0).mean() > (before >= 0).mean() + 0.2
    # the same filters, but the capacitors can only be cut
    one_way = tuned_yield(start, BANDPASS, tolerance, {"C1": (0.7, 1), "C2": (0.7, 1)}, count=40)
    assert (one_way[0] == before).all() and (before >= 0).mean() < (one_way[1] >= 0).mean() < (after >= 0).mean()
    for tuners, message in (({"R9": (0.9, 1)}, "must be an L"), ({"C1": (1.1, 1.2)}, "must contain 1")):
        with pytest.raises(ValueError, match=message):
            tuned_yield(start, BANDPASS, tolerance, tuners)


def test_useful_tuners_are_chosen():
    """The coils are off, so the capacitors of both resonators help and one that can hardly be moved does not."""
    start, r = optimize(resonators(), BANDPASS).facts, (0.7, 1.4)
    chosen = choose_tuners(start, BANDPASS, {"L": 0.1}, {"C1": r, "Cin": (0.999, 1.001), "C2": r}, count=12)
    assert {n for n, _ in chosen[:2]} == {"C1", "C2"} and chosen[-1][1] >= 0.9
    shares = [s for _, s in chosen]
    assert shares == sorted(shares)


def test_trimmers_are_added():
    facts = with_trimmers(resonators(), ["a", "b"], 0.3e-12)
    assert [(e.name, e.nodes) for e in facts.circuit.elements[-2:]] == [("Ct1", ["a", "0"]), ("Ct2", ["b", "0"])]
    assert len(resonators().circuit.elements) == 7
    with pytest.raises(ValueError, match="no such node"):
        with_trimmers(resonators(), ["z"], 1e-12)


def test_cutting_a_line():
    """A line that is too long can be cut to the right length, one that is too short cannot."""
    goals = [Goal("return_loss", 0.98e9, 1.02e9, 32)]
    for length, good in ((22.5e-3 * 1.06, 1), (22.5e-3 * 0.9, 0)):
        model = Sizes(matching_line(simple_line), {"w": 0.72e-3, "l": length})
        before, after = trimmed_yield(model, goals, {"l": 0.1e-3}, {"l": 0.15}, count=10)
        assert (before < 0).all() and (after >= 0).mean() == good


def test_retuning_of_sizes():
    model = Sizes(matching_line(simple_line), {"w": 0.72e-3, "l": 22.5e-3})
    moved = retune_sizes(model, [Goal("return_loss", 0.9e9, 1.1e9, 10)], [0.1e9, 0.5e9])
    assert moved[0.5e9].changed["l"][1] == pytest.approx(15e-3, rel=5e-3)  # a quarter of the wave at 1.5 GHz
    assert moved[0.5e9].changed["l"][0] == moved[0.1e9].changed["l"][1]
    with pytest.raises(ValueError, match="one way"):
        retune_sizes(model, BANDPASS[:1], [-1e6, 1e6])
