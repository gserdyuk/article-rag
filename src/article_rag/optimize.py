"""Fit the values of a circuit to a mask, and see what the tolerances of the parts do to it.

The mask is a list of goals. The optimizer looks for the largest margin: all goals with `weight` are exceeded by
margin * weight dB. It is a local search (Levenberg-Marquardt over the logarithms of the values), so it needs a circuit
that already works roughly, and it does not change the connections.

`optimize` changes the values of a circuit, `optimize_sizes` the sizes of a printed filter, `centre` moves the values so
that more filters with real parts meet the mask. `retune` moves a filter in frequency, `tuned_yield` shows how much it
helps to tune every made filter."""
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from .circuit import s_parameters
from .device import DeviceFacts, Element, Param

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
    changed: dict[str, tuple[float, float]] = field(default_factory=dict)  # "L1.L" or the name of a size: before, after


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
        return self.excess_of(*s_parameters(facts, self.freq, **self.losses))

    def excess_of(self, s11: np.ndarray, s21: np.ndarray) -> np.ndarray:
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
    """The same circuit with the values of every group multiplied by its factor."""
    change = {place: float(factor) for group, factor in zip(groups, factors) for place in group}
    elements = [e if not any((i, j) in change for j in range(len(e.params))) else e.model_copy(update={"params": [
        p.model_copy(update={"value": p.value * change.get((i, j), 1.0)}) for j, p in enumerate(e.params)]})
        for i, e in enumerate(facts.circuit.elements)]
    return facts.model_copy(update={"circuit": facts.circuit.model_copy(update={"elements": elements})})


def _solve(residual: Callable, x: np.ndarray, lower, upper, steps: int) -> np.ndarray:
    """Levenberg-Marquardt within limits: makes the squares of the residual small."""
    damping, r = 1e-2, residual(x)
    for _ in range(steps):
        if not r.any():
            break
        jac = np.stack([(residual(x + d) - r) / 1e-5 for d in 1e-5 * np.eye(len(x))], axis=1)
        normal, slope = jac.T @ jac, jac.T @ r
        # a value with almost no effect must not make a huge step, so its share of the damping has a floor
        scale = np.diag(normal) + 1e-3 * np.diag(normal).max() + 1e-12
        for _ in range(8):
            try:
                move = np.linalg.solve(normal + damping * np.diag(scale), -slope)
            except np.linalg.LinAlgError:
                damping *= 5
                continue
            y = np.clip(x + move * min(1, 0.3 / max(np.abs(move).max(), 1e-300)), lower, upper)
            new = residual(y)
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


def _climb(problem: Problem, at: Callable, start: np.ndarray, lower, upper, rounds: int, steps: int,
           enough: float = np.inf):
    """The best point and its margin; `at(x)` is the circuit at a point. Stops as soon as the margin is `enough`."""
    best = np.clip(start, lower, upper)
    top = problem.margin(at(best))
    # aim a little above the best margin; a miss still shows a better point or halves the aim
    ahead = max(1.0, -top)
    for _ in range(rounds):
        if top >= enough:
            break
        x = _solve(lambda x: np.minimum(problem.excess(at(x)) - (top + ahead) * problem.weight, 0), best, lower, upper, steps)
        margin = problem.margin(at(x))
        if margin > top + 1e-4:
            best, reached, top = x, margin >= top + 0.9 * ahead, margin
            ahead *= 1.5 if reached else 0.7
        else:
            ahead *= 0.3
        if ahead < 1e-3:
            break
    return best, top


def _room(facts: DeviceFacts, groups, span: float, limits: Mapping[str, tuple[float, float]] | None):
    """How far the logarithm of every group may move."""
    if not groups:
        raise ValueError("there is nothing to change in this circuit")
    lower, upper = np.full(len(groups), -np.log(span)), np.full(len(groups), np.log(span))
    for k, group in enumerate(groups):
        p = facts.circuit.elements[group[0][0]].params[group[0][1]]
        if limits and p.name in limits:
            low, high = np.log(np.array(limits[p.name]) / abs(p.value))
            # limits of what can be made are stronger than the span
            lower[k], upper[k] = np.clip(lower[k], low, high), np.clip(upper[k], low, high)
    return lower, upper


def _fit(facts: DeviceFacts, groups, x, margin: float) -> Fit:
    out, changed = apply(facts, groups, np.exp(x)), {}
    for group in groups:
        for i, j in group:
            e = facts.circuit.elements[i]
            changed[f"{e.name}.{e.params[j].name}"] = (e.params[j].value, out.circuit.elements[i].params[j].value)
    return Fit(out, margin, changed)


def optimize(facts: DeviceFacts, goals: Sequence[Goal], only: Sequence[str] | None = None, span: float = 10,
             limits: Mapping[str, tuple[float, float]] | None = None, rounds: int = 40, steps: int = 25, tied: bool = True,
             **loss) -> Fit:
    """`only`: names of the elements that may change. A value stays within a factor of `span` of the start.
    `limits`: "L", "C", "z0", "deg" -> the smallest and the largest value that can be made.
    `tied`: equal values stay equal. `loss`: line_q, coil_q, capacitor_q of `s_parameters`."""
    problem, groups = Problem(facts, goals, **loss), ties(facts, only)
    if not tied:
        groups = [[place] for group in groups for place in group]
    lower, upper = _room(facts, groups, span, limits)
    x, margin = _climb(problem, lambda x: apply(facts, groups, np.exp(x)), np.zeros(len(groups)), lower, upper, rounds, steps)
    return _fit(facts, groups, x, margin)


def _parts(facts: DeviceFacts, tolerance: Mapping[str, float]):
    places = [([(i, j)], tolerance[p.name]) for i, e in enumerate(facts.circuit.elements)
              for j, p in enumerate(e.params) if tolerance.get(p.name)]
    if not places:
        raise ValueError("the tolerance concerns no element of this circuit")
    return [g for g, _ in places], np.array([t for _, t in places])


def yield_(facts: DeviceFacts, goals: Sequence[Goal], tolerance: Mapping[str, float], count: int = 300, seed: int = 0,
           **loss) -> tuple[float, np.ndarray]:
    """Share of filters that meet the mask, and the margin of each, if every part is off on its own.
    `tolerance`: "L", "C", "z0", "deg", "R" -> largest relative deviation, all deviations equally likely."""
    problem, rng, (groups, limits) = Problem(facts, goals, **loss), np.random.default_rng(seed), _parts(facts, tolerance)
    margins = np.array([problem.margin(apply(facts, groups, 1 + limits * rng.uniform(-1, 1, len(groups)))) for _ in range(count)])
    return float((margins >= 0).mean()), margins


def centre(facts: DeviceFacts, goals: Sequence[Goal], tolerance: Mapping[str, float], only: Sequence[str] | None = None,
           span: float = 10, limits: Mapping[str, tuple[float, float]] | None = None, count: int = 200, seed: int = 1,
           steps: int = 12, **loss) -> Fit:
    """Moves the values so that more filters with these tolerances meet the mask; the margin of the exact values may
    become smaller. Start from the result of `optimize`. The same `count` random filters are tried at every point. Their
    S-parameters are taken linear in the deviations; which point is the best is decided by the full calculation. Check
    the result with `yield_` and another seed."""
    problem, groups, (parts, size) = Problem(facts, goals, **loss), ties(facts, only), _parts(facts, tolerance)
    lower, upper = _room(facts, groups, span, limits)
    u = np.random.default_rng(seed).uniform(-1, 1, (count, len(parts)))
    small = 1e-3 * np.diag(size)

    def shortfall(x) -> np.ndarray:
        """Of every random filter at every point of the mask, dB, zero where the goal is met."""
        here = apply(facts, groups, np.exp(x))
        exact = np.array(s_parameters(here, problem.freq, **problem.losses))
        slope = np.array([s_parameters(apply(here, parts, 1 + d), problem.freq, **problem.losses) for d in small]) - exact
        s = exact + 1e3 * np.tensordot(u, slope, 1)
        return np.minimum(problem.excess_of(s[:, 0], s[:, 1]), 0)

    def share(x) -> float:
        return yield_(apply(facts, groups, np.exp(x)), goals, tolerance, count, seed, **loss)[0]

    x = best = np.clip(np.zeros(len(groups)), lower, upper)
    top = share(best)
    # first all shortfalls count by their size, then more and more only whether there is one: filters that are far off
    # are given up in favour of those that nearly pass
    for scale in (np.inf, 2.0, 1.0, 0.5):
        def residual(x):
            e = shortfall(x)
            if np.isinf(scale):
                return e.ravel()
            return np.sqrt(-np.expm1(-(e**2).sum(axis=1) / scale**2 / 4))
        x = _solve(residual, x, lower, upper, steps)
        now = share(x)
        if now > top:
            best, top = x, now
    return _fit(facts, groups, best, problem.margin(apply(facts, groups, np.exp(best))))


class Sizes:
    """The circuit of a printed filter near given sizes. `build` turns sizes into a circuit and may be slow. Between its
    calls every value of the circuit is a power function of the sizes."""

    def __init__(self, build: Callable[[dict[str, float]], DeviceFacts], sizes: Mapping[str, float], threads: int = 4):
        if min(sizes.values()) <= 0:
            raise ValueError("sizes must be positive")
        self.build, self.names = build, list(sizes)
        self.x, self.facts = np.log(list(sizes.values())), build(dict(sizes))
        moves = 1e-3 * np.eye(len(self.names))
        with ThreadPoolExecutor(threads) as pool:
            around = list(pool.map(lambda d: self._ratio(self._built(self.x + d)), moves))
        self.slope = np.array(around).T / 1e-3

    def sizes(self, x) -> dict[str, float]:
        return dict(zip(self.names, map(float, np.exp(x))))

    def _built(self, x) -> DeviceFacts:
        return self.build(self.sizes(x))

    def _ratio(self, other: DeviceFacts) -> np.ndarray:
        old, new = ([(e.name, p.name, p.value) for e in f.circuit.elements for p in e.params] for f in (self.facts, other))
        if [v[:2] for v in old] != [v[:2] for v in new]:
            raise ValueError("the elements of the circuit must not depend on the sizes")
        return np.array([np.log(b[2] / a[2]) if a[2] and a[2] * b[2] > 0 else 0.0 for a, b in zip(old, new)])

    def at(self, x) -> DeviceFacts:
        factors = iter(np.exp(self.slope @ (np.asarray(x) - self.x)))
        elements = [e.model_copy(update={"params": [p.model_copy(update={"value": p.value * float(next(factors))})
                                                    for p in e.params]}) for e in self.facts.circuit.elements]
        return self.facts.model_copy(update={"circuit": self.facts.circuit.model_copy(update={"elements": elements})})

    def scaled(self, k: float) -> np.ndarray:
        """Sizes with all electrical lengths, L and C multiplied by `k` and the impedances kept, as nearly as possible:
        the same filter at a frequency `k` times lower."""
        wanted = np.array([np.log(k) if p.name in ("deg", "deg_o", "L", "C", "length") else 0.0
                           for e in self.facts.circuit.elements for p in e.params])
        return self.x + np.linalg.lstsq(self.slope, wanted, rcond=1e-6)[0]

    def learn(self, x) -> DeviceFacts:
        """Exact circuit at `x`; the slope is corrected so that it leads there (Broyden)."""
        exact, d = self._built(x), x - self.x
        if d @ d:
            self.slope = self.slope + np.outer(self._ratio(exact) - self.slope @ d, d) / (d @ d)
        return exact

    def move(self, x, exact: DeviceFacts) -> None:
        self.x, self.facts = x, exact


def optimize_sizes(model: Sizes, goals: Sequence[Goal], limits: Mapping[str, tuple[float, float]] | None = None,
                   only: Sequence[str] | None = None, trust: float = 0.1, rounds: int = 8, **loss) -> Fit:
    """`limits`: name of a size -> the smallest and the largest that can be made. `only`: the sizes that may change.
    `trust`: largest relative step before the next exact calculation. `model` moves to the best sizes."""
    problem, start = Problem(model.facts, goals, **loss), model.x
    free = np.array([only is None or n in only for n in model.names])
    if not free.any():
        raise ValueError("there is no such size")
    bounds = np.log([(limits or {}).get(n, (1e-12, 1e12)) for n in model.names]).T
    outside = [n for n, x, low, high, f in zip(model.names, model.x, *bounds, free) if f and not low - 1e-9 <= x <= high + 1e-9]
    if outside:
        raise ValueError(f"outside the limits at the start: {', '.join(outside)}")
    top = problem.margin(model.facts)
    for _ in range(rounds):
        lower = np.where(free, np.maximum(model.x - trust, bounds[0]), model.x)
        upper = np.where(free, np.minimum(model.x + trust, bounds[1]), model.x)
        x, hoped = _climb(problem, model.at, model.x, lower, upper, 25, 15)
        if hoped < top + 0.02:
            break
        exact = model.learn(x)
        margin = problem.margin(exact)
        gained = (margin - top) / (hoped - top)
        if gained > 0:
            top = margin
            model.move(x, exact)
        trust *= 1.5 if gained > 0.7 else 1 if gained > 0.2 else 0.4
    before, after = np.exp(start), model.sizes(model.x)
    return Fit(model.facts, top, {n: (float(b), after[n]) for n, b in zip(model.names, before)})


def yield_of_sizes(model: Sizes, goals: Sequence[Goal], tolerance: Mapping[str, float], count: int = 300, seed: int = 0,
                   **loss) -> tuple[float, np.ndarray]:
    """As `yield_`, but `tolerance` is the largest deviation of a size in its own unit, metres as a rule. The height and
    the permittivity of the substrate can be sizes too. Uses the local model, so there is no slow calculation."""
    problem, rng = Problem(model.facts, goals, **loss), np.random.default_rng(seed)
    if unknown := set(tolerance) - set(model.names):
        raise ValueError(f"no such size: {', '.join(sorted(unknown))}")
    largest, value = np.array([tolerance.get(n, 0.0) for n in model.names]), np.exp(model.x)
    if np.any(largest >= value):
        raise ValueError("a tolerance is larger than the size")
    margins = np.array([problem.margin(model.at(np.log(value + largest * rng.uniform(-1, 1, value.size)))) for _ in range(count)])
    return float((margins >= 0).mean()), margins


def shifted(goals: Sequence[Goal], shift: float, keep: Literal["hertz", "percent"] = "hertz") -> list[Goal]:
    """The mask moved by `shift` hertz. `keep`: what stays the same, the bandwidth in hertz or in percent. The centre is
    that of all goals for the passband."""
    band = [g for g in goals if g.what != "rejection"]
    if not band:
        raise ValueError("the mask has no passband")
    centre = (min(g.start for g in band) + max(g.stop for g in band)) / 2
    if shift <= -centre:
        raise ValueError("the shift is larger than the centre frequency")
    k = 1 + shift / centre
    return [replace(g, start=g.start * k, stop=g.stop * k) if keep == "percent" else
            replace(g, start=g.start + shift, stop=g.stop + shift) for g in goals]


def retune(facts: DeviceFacts, goals: Sequence[Goal], shifts: Sequence[float], keep: Literal["hertz", "percent"] = "hertz",
           only: Sequence[str] | None = None, limits: Mapping[str, tuple[float, float]] | None = None, **loss) -> dict[float, Fit]:
    """The filter moved by each of `shifts`, in hertz; `goals` is the mask before the move. Each shift starts from the
    nearest one that is done. With `only` the result shows how far the filter can be tuned with these elements alone.
    `limits` as in `optimize`."""
    groups = ties(facts, only)
    band = [g for g in goals if g.what != "rejection"]
    done: dict[float, Fit] = {}
    for shift in sorted(set(shifts), key=abs):
        mask = shifted(goals, shift, keep)
        centre = (min(g.start for g in band) + max(g.stop for g in band)) / 2
        near = min((s for s in done if s * shift >= 0), key=lambda s: abs(s - shift), default=0.0)
        base = done[near].facts if near in done else facts
        # all values in proportion to the wavelength; a capacitor or a coil alone must change as its square
        k, problem = (centre + near) / (centre + shift), Problem(facts, mask, **loss)
        guesses = [apply(base, groups, [1.0 if base.circuit.elements[g[0][0]].params[g[0][1]].name == "z0" else k**n
                                        for g in groups]) for n in (0, 1, 2)]
        lower, upper = _room(facts, groups, 1e3, limits)
        starts = [np.clip([np.log(f.circuit.elements[g[0][0]].params[g[0][1]].value
                                  / facts.circuit.elements[g[0][0]].params[g[0][1]].value) for g in groups], lower, upper)
                  for f in guesses]
        at = lambda x: apply(facts, groups, np.exp(x))
        start = max(starts, key=lambda x: problem.margin(at(x)))
        x, margin = _climb(problem, at, start, lower, upper, 40, 25)
        done[shift] = _fit(facts, groups, x, margin)
    return {s: done[s] for s in sorted(done)}


def retune_sizes(model: Sizes, goals: Sequence[Goal], shifts: Sequence[float], keep: Literal["hertz", "percent"] = "hertz",
                 **options) -> dict[float, Fit]:
    """As `retune`, for sizes; `options` as in `optimize_sizes`. All shifts must go one way, the model ends at the last."""
    loss = {k: v for k, v in options.items() if k not in ("limits", "only", "trust", "rounds")}
    only, limits = options.get("only"), options.get("limits") or {}
    low, high = np.log([limits.get(n, (1e-12, 1e12)) for n in model.names]).T
    band = [g for g in goals if g.what != "rejection"]
    if min(shifts) < 0 < max(shifts):
        raise ValueError("shift one way at a time: the model moves with the filter")
    done, now = {}, 0.0
    for s in sorted(set(shifts), key=abs):
        mask = shifted(goals, s, keep)
        centre = (min(g.start for g in band) + max(g.stop for g in band)) / 2
        x = np.clip(model.scaled((centre + now) / (centre + s)), low, high)
        x = np.where([only is None or n in only for n in model.names], x, model.x)
        problem, before = Problem(model.facts, mask, **loss), model.sizes(model.x)
        exact = model.learn(x)
        if problem.margin(exact) > problem.margin(model.facts):
            model.move(x, exact)
        fit = optimize_sizes(model, mask, **options)
        done[s], now = replace(fit, changed={n: (before[n], b) for n, (_, b) in fit.changed.items()}), s
    return done


def with_trimmers(facts: DeviceFacts, nodes: Sequence[str], farad: float) -> DeviceFacts:
    """Trimming capacitors from these nodes to the ground, named Ct1, Ct2, ...; the other values must then be optimized
    again, with the trimmers in the middle of their range."""
    known = {n for e in facts.circuit.elements for n in e.nodes}
    if missing := set(nodes) - known:
        raise ValueError(f"no such node: {', '.join(sorted(missing))}")
    new = [Element(name=f"Ct{i}", kind="C", nodes=[n, "0"], params=[Param(name="C", value=farad)]) for i, n in enumerate(nodes, 1)]
    if clash := {e.name for e in new} & {e.name for e in facts.circuit.elements}:
        raise ValueError(f"the circuit already has {', '.join(sorted(clash))}")
    circuit = facts.circuit.model_copy(update={"elements": [*facts.circuit.elements, *new]})
    return facts.model_copy(update={"circuit": circuit})


def _tuner_places(facts: DeviceFacts, tuners: Mapping[str, tuple[float, float]]):
    """Place of the value and logarithms of the range for every tuner, in the order of `tuners`."""
    if any(not 0 < low <= 1 <= high for low, high in tuners.values()):
        raise ValueError("the range of a tuner must contain 1, where it stands before tuning")
    found = {e.name: (i, next((j for j, p in enumerate(e.params) if p.name in ("L", "C", "deg")), None))
             for i, e in enumerate(facts.circuit.elements)}
    if not tuners or any(found.get(n, (0, None))[1] is None for n in tuners):
        raise ValueError("a tuner must be an L, a C or a line of this circuit")
    return [[found[n]] for n in tuners], np.log(np.array(list(tuners.values())))


def _tuned(problem: Problem, made: Sequence[Callable], low, high) -> tuple[np.ndarray, np.ndarray]:
    """Margins of the made filters before and after tuning; a filter that is good is not touched."""
    before, after = [], []
    for at in made:
        nothing = np.zeros(len(low))
        before.append(problem.margin(at(nothing)))
        after.append(before[-1] if before[-1] >= 0 else _climb(problem, at, nothing, low, high, 12, 12, enough=0.0)[1])
    return np.array(before), np.array(after)


def tuned_yield(facts: DeviceFacts, goals: Sequence[Goal], tolerance: Mapping[str, float],
                tuners: Mapping[str, tuple[float, float]], count: int = 60, seed: int = 0, **loss) -> tuple[np.ndarray, np.ndarray]:
    """Margins of filters with random deviations before and after each of them is tuned on its own. `tuners`: name of an
    element -> how many times its L, C or electrical length can be made smaller and larger, (0.9, 1) if a line can only
    be cut. The tuner is set by the full S11 and S21, as with a network analyser."""
    problem, rng, (parts, size) = Problem(facts, goals, **loss), np.random.default_rng(seed), _parts(facts, tolerance)
    places, ranges = _tuner_places(facts, tuners)
    made = [apply(facts, parts, 1 + size * rng.uniform(-1, 1, len(parts))) for _ in range(count)]
    return _tuned(problem, [lambda x, f=f: apply(f, places, np.exp(x)) for f in made], *ranges.T)


def choose_tuners(facts: DeviceFacts, goals: Sequence[Goal], tolerance: Mapping[str, float],
                  candidates: Mapping[str, tuple[float, float]], enough: float = 0.95, most: int = 8, count: int = 24,
                  seed: int = 1, **loss) -> list[tuple[str, float]]:
    """Few tuners instead of all: each time the one is added that brings the made filters nearest to the mask. Returns the
    names with the yield reached after each; it was seen on the same `count` filters, so check it with `tuned_yield`.
    A set found one by one is not always the smallest."""
    problem, rng, (parts, size) = Problem(facts, goals, **loss), np.random.default_rng(seed), _parts(facts, tolerance)
    places, ranges = _tuner_places(facts, candidates)
    names, chosen, out = list(candidates), [], []
    made = [apply(facts, parts, 1 + size * rng.uniform(-1, 1, len(parts))) for _ in range(count)]
    set_to, margins = [np.zeros(0)] * count, np.array([problem.margin(f) for f in made])
    while len(chosen) < min(most, len(names)) and (margins >= 0).mean() < enough:
        best = None
        for k in set(range(len(names))) - set(chosen):
            trial = [*chosen, k]
            where, low, high = [places[i] for i in trial], *ranges[trial].T
            xs, ms = list(set_to), margins.copy()
            for i, f in enumerate(made):
                if margins[i] < 0:
                    x, m = _climb(problem, lambda x: apply(f, where, np.exp(x)), np.append(set_to[i], 0.0), low, high, 5, 6, enough=0.0)
                    xs[i], ms[i] = x, m
                else:
                    xs[i] = np.append(set_to[i], 0.0)
            score = np.minimum(ms, 0).mean()
            if best is None or score > best[0]:
                best = score, k, xs, ms
        _, k, set_to, margins = best
        chosen.append(k)
        out.append((names[k], float((margins >= 0).mean())))
    return out


def trimmed_yield(model: Sizes, goals: Sequence[Goal], tolerance: Mapping[str, float], cuts: Mapping[str, float],
                  count: int = 60, seed: int = 0, **loss) -> tuple[np.ndarray, np.ndarray]:
    """As `tuned_yield`, for a printed filter: `cuts` is the largest part of a length or a width that can be cut off,
    nothing can be added. So make the sizes in `cuts` a little larger than the best ones."""
    problem, rng = Problem(model.facts, goals, **loss), np.random.default_rng(seed)
    if unknown := (set(tolerance) | set(cuts)) - set(model.names):
        raise ValueError(f"no such size: {', '.join(sorted(unknown))}")
    if any(not 0 < c < 1 for c in cuts.values()):
        raise ValueError("a cut is a part of the size between 0 and 1")
    largest, value = np.array([tolerance.get(n, 0.0) for n in model.names]), np.exp(model.x)
    if np.any(largest >= value):
        raise ValueError("a tolerance is larger than the size")
    pick = np.eye(len(model.names))[[model.names.index(n) for n in cuts]]
    made = [np.log(value + largest * rng.uniform(-1, 1, value.size)) for _ in range(count)]
    low = np.log1p(-np.array(list(cuts.values())))
    return _tuned(problem, [lambda x, m=m: model.at(m + x @ pick) for m in made], low, np.zeros(len(cuts)))
