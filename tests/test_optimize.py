import numpy as np
import pytest

from article_rag.device import Circuit, DeviceFacts, Element, Param, Port
from article_rag.optimize import Goal, Problem, optimize, yield_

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
