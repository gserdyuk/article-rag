"""Fit the values of a circuit to a mask, and see what the tolerances of the parts do to it.

The mask is a list of goals. The optimizer looks for the largest margin: all goals with `weight` are exceeded by
margin * weight dB. It is a local search (Levenberg-Marquardt over the logarithms of the values), so it needs a circuit
that already works roughly, and it does not change the connections."""
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .circuit import s_parameters
from .device import DeviceFacts

TUNED = {"L": ("L",), "C": ("C",), "line": ("z0", "deg"), "open_stub": ("z0", "deg"), "short_stub": ("z0", "deg")}


@dataclass(frozen=True)
class Goal:
    """`what` in positive dB between two frequencies: loss at most `level`, return loss or rejection at least `level`."""

    what: Literal["loss", "return_loss", "rejection"]
    start: float  # hertz
    stop: float
    level: float  # dB
    weight: float = 1.0  # 0: must hold, but more is of no use
    points: int = 41


@dataclass
class Fit:
    facts: DeviceFacts
    margin: float  # dB, negative if the mask is not met
    changed: dict[str, tuple[float, float]] = field(default_factory=dict)  # "L1.L": before, after


class Problem:
    def __init__(self, facts: DeviceFacts, goals: Sequence[Goal], **loss):
        if not goals or any(g.start <= 0 or g.stop < g.start for g in goals):
            raise ValueError("a goal needs positive frequencies in rising order")
        self.facts, self.goals, self.losses = facts, goals, loss
        self.freq = np.concatenate([np.linspace(g.start, g.stop, g.points) for g in goals])
        self.part = np.repeat(np.arange(len(goals)), [g.points for g in goals])
        self.sign = np.array([-1.0 if g.what == "loss" else 1.0 for g in goals])[self.part]
        self.level = np.array([g.level for g in goals])[self.part]
        self.weight = np.array([g.weight for g in goals], float)[self.part]
        self.reflected = np.array([g.what == "return_loss" for g in goals])[self.part]

    def excess(self, facts: DeviceFacts) -> np.ndarray:
        """How many dB better than the goal at every point. Deep zeros are cut: they are of no use to the mask."""
        s11, s21 = s_parameters(facts, self.freq, **self.losses)
        value = -20 * np.log10(np.maximum(np.abs(np.where(self.reflected, s11, s21)), 1e-10))
        return np.minimum(self.sign * (value - self.level), 60)

    def margin(self, facts: DeviceFacts) -> float:
        """The largest m for which every goal is exceeded by m * weight."""
        e = self.excess(facts)
        hard = e[self.weight == 0]
        if hard.size and hard.min() < -1e-3:
            return float(hard.min())
        soft = self.weight > 0
        return float((e[soft] / self.weight[soft]).min()) if soft.any() else 0.0


def ties(facts: DeviceFacts, only: Sequence[str] | None = None) -> list[list[tuple[int, int]]]:
    """Values that change together: equal values of one kind stay equal, so a symmetric filter stays symmetric."""
    groups: dict[tuple, list[tuple[int, int]]] = {}
    for i, e in enumerate(facts.circuit.elements):
        if only is not None and e.name not in only:
            continue
        for j, p in enumerate(e.params):
            if p.name in TUNED.get(e.kind, ()):
                groups.setdefault((e.kind, p.name, float(f"{abs(p.value):.4g}")), []).append((i, j))
    return list(groups.values())


def apply(facts: DeviceFacts, groups, factors) -> DeviceFacts:
    out = facts.model_copy(update={"circuit": facts.circuit.model_copy(deep=True)})
    for group, factor in zip(groups, factors):
        for i, j in group:
            out.circuit.elements[i].params[j].value *= float(factor)
    return out


def optimize(facts: DeviceFacts, goals: Sequence[Goal], only: Sequence[str] | None = None, span: float = 10,
             rounds: int = 40, steps: int = 25, **loss) -> Fit:
    """`only`: names of the elements that may change. A value stays within a factor of `span` of the start.
    `loss`: line_q, coil_q, capacitor_q of `s_parameters`."""
    problem, groups = Problem(facts, goals, **loss), ties(facts, only)
    if not groups:
        raise ValueError("there is nothing to change in this circuit")
    limit = np.log(span)
    x = best = np.zeros(len(groups))
    top = problem.margin(facts)

    def residual(x, target):
        return np.minimum(problem.excess(apply(facts, groups, np.exp(x))) - target * problem.weight, 0)

    def solve(x, target):
        damping, r = 1e-2, residual(x, target)
        for _ in range(steps):
            if not r.any():
                break
            jac = np.stack([(residual(x + d, target) - r) / 1e-5 for d in 1e-5 * np.eye(len(x))], axis=1)
            normal, slope = jac.T @ jac, jac.T @ r
            for _ in range(8):
                move = np.linalg.solve(normal + damping * (np.diag(np.diag(normal)) + 1e-9 * np.eye(len(x))), -slope)
                y = np.clip(x + np.clip(move, -0.3, 0.3), -limit, limit)
                new = residual(y, target)
                if new @ new < r @ r:
                    gain = 1 - (new @ new) / (r @ r)
                    x, r, damping = y, new, damping / 5
                    break
                damping *= 5
            else:
                break
            if gain < 1e-6:
                break
        return x

    # aim a little above the best margin; a miss still shows a better point or halves the aim
    ahead = max(1.0, -top)
    for _ in range(rounds):
        x = solve(best, top + ahead)
        margin = problem.margin(apply(facts, groups, np.exp(x)))
        if margin > top + 1e-4:
            best, reached, top = x, margin >= top + 0.9 * ahead, margin
            ahead *= 1.5 if reached else 0.7
        else:
            ahead *= 0.3
        if ahead < 1e-3:
            break
    out = apply(facts, groups, np.exp(best))
    changed = {}
    for group in groups:
        for i, j in group:
            e, new = facts.circuit.elements[i], out.circuit.elements[i].params[j].value
            changed[f"{e.name}.{e.params[j].name}"] = (e.params[j].value, new)
    return Fit(out, top, changed)


def yield_(facts: DeviceFacts, goals: Sequence[Goal], tolerance: dict[str, float], count: int = 300, seed: int = 0,
           **loss) -> tuple[float, np.ndarray]:
    """Share of filters that meet the mask, and the margin of each, if every part is off on its own.
    `tolerance`: "L", "C", "z0", "deg", "R" -> largest relative deviation, all deviations equally likely."""
    problem, rng = Problem(facts, goals, **loss), np.random.default_rng(seed)
    places = [([(i, j)], tolerance[p.name]) for i, e in enumerate(facts.circuit.elements)
              for j, p in enumerate(e.params) if tolerance.get(p.name)]
    groups, limits = [g for g, _ in places], np.array([t for _, t in places])
    margins = np.array([problem.margin(apply(facts, groups, 1 + limits * rng.uniform(-1, 1, len(groups)))) for _ in range(count)])
    return float((margins >= 0).mean()), margins
