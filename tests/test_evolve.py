import numpy as np
import pytest

from article_rag.circuit import s_parameters
from article_rag.evolve import canonical, evolve, from_facts, mutate, simplify, to_facts
from article_rag.optimize import Goal, Problem, optimize

W = 2 * np.pi
LADDER = [("C", "in", "0", 1.0), ("L", "in", "out", 2.0), ("C", "out", "0", 1.0)]


def elliptic_rejection(order, return_loss, edge):
    """The most that any filter of this order can reject from `edge` on; edge of the passband 1. By the nome."""
    def agm(a, b):
        for _ in range(40):
            a, b = (a + b) / 2, np.sqrt(a * b)
        return a
    k, m = 1 / edge, np.arange(1, 30)
    q = np.exp(-np.pi * agm(1, np.sqrt(1 - k * k)) / agm(1, k)) ** order
    k1 = 4 * np.sqrt(q) * np.prod((1 + q ** (2 * m)) / (1 + q ** (2 * m - 1))) ** 4
    return 10 * np.log10(1 + 1 / (10 ** (return_loss / 10) - 1) / k1**2)


def mask(edge=1.5):
    return [Goal("return_loss", 1e-3 / W, 1 / W, 20, weight=0), Goal("rejection", edge / W, 8 / W, 0, points=61)]


def test_simplify_keeps_the_response():
    messy = [("C", "0", "in", 0.4), ("C", "in", "0", 0.6), ("L", "in", "x", 0.5), ("L", "y", "x", 1.5), ("C", "x", "x", 9.0),
             ("L", "y", "out", 1e-12), ("C", "out", "0", 1.0), ("C", "y", "loose", 1.0), ("L", "loose", "end", 1.0)]
    clean = simplify(messy)
    assert sorted(p[0] for p in clean) == ["C", "C", "L"] and canonical(clean) == canonical(LADDER)
    f = np.linspace(0.05, 0.5, 9)
    assert np.allclose(s_parameters(to_facts(clean, (1, 1)), f), s_parameters(to_facts(LADDER, (1, 1)), f))
    assert simplify([("L", "in", "0", 1.0), ("C", "out", "0", 1.0)]) == ()  # through the ground only
    assert simplify([*LADDER, ("L", "p", "q", 1.0), ("C", "p", "q", 1.0)]) == ()  # a part that is not connected


def test_canonical_form():
    a = [("L", "in", "1", 1.0), ("C", "1", "0", 1.0), ("L", "1", "2", 1.0), ("C", "2", "0", 1.0), ("C", "in", "2", 1.0), ("L", "2", "out", 1.0)]
    names = {"1": "z", "2": "k"}
    renamed = [(k, names.get(q, q), names.get(p, p), 5.0) for k, p, q, _ in reversed(a)]
    mirrored = [(k, *({"in": "out", "out": "in"}.get(n, n) for n in (p, q)), 1.0) for k, p, q, _ in a]
    assert canonical(a) == canonical(renamed) == canonical(mirrored)
    assert canonical(a, symmetric=False) != canonical(mirrored, symmetric=False)
    trap = [("L", "in", "out", 1.0), ("L", "in", "1", 1.0), ("C", "1", "0", 1.0)]
    other_order = [("L", "in", "out", 1.0), ("C", "in", "1", 1.0), ("L", "1", "0", 1.0)]
    assert canonical(trap) == canonical(other_order) != canonical(LADDER)


def test_mutations_give_circuits_that_can_be_calculated():
    rng, parts, seen = np.random.default_rng(0), tuple(LADDER), set()
    for _ in range(300):
        child, change = mutate(parts, rng, 1.0, 1.0)
        assert change
        if child and len(child) <= 8:
            seen.add(canonical(child))
            s11, s21 = s_parameters(to_facts(child, (1, 1)), [0.0917, 0.2339])
            assert np.allclose(abs(s11) ** 2 + abs(s21) ** 2, 1)
            parts = child
    assert len(seen) > 50


def test_optimizer_reaches_the_elliptic_filter():
    """Known connections with two traps, rough values: the limit of theory for order 5."""
    parts = [("C", "0", "in", 1.0), ("L", "in", "1", 1.0), ("C", "in", "1", 0.1), ("C", "0", "1", 1.7), ("L", "1", "out", 1.0),
             ("C", "1", "out", 0.3), ("C", "0", "out", 0.8)]
    fit = optimize(to_facts(parts, (1, 1)), mask(), tied=False)
    assert fit.margin == pytest.approx(elliptic_rejection(5, 20, 1.5), abs=0.2)


def test_search_finds_a_trap_and_does_not_exceed_theory():
    log = []
    found = evolve(mask(), ohms=(1, 1), most_elements=5, tries=70, batch=10, seed=1, effort=8, journal=log.append)
    chebyshev = 10 * np.log10(1 + np.cosh(3 * np.arccosh(1.5)) ** 2 / 99)
    assert max(f.margin for f in found.values()) > chebyshev + 5  # three elements without a trap
    assert all(f.margin < elliptic_rejection(n, 20, 1.5) + 0.2 for n, f in found.items() if n > 1)
    assert len(log) == 70 == len({e["after"] for e in log}) and all(e["change"] for e in log[2:])
    for n, f in found.items():
        facts = to_facts(f.parts, (1, 1))
        assert len(f.parts) == n and Problem(facts, mask()).margin(facts) == pytest.approx(f.margin, abs=1e-6)
        assert canonical(from_facts(facts)) == f.key
