"""Genetic generator of filter circuits: random changes of the connections of L and C, selection by calculation.

The rules: circuits are compared only after their values are optimized; the best ones are kept for every number of
elements, not one winner; a circuit that was already tried is recognized in any drawing; every attempt, also a failed
one, goes to a journal. There is no LLM here: random changes are the reference it has to beat."""
import itertools
import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import asdict, dataclass

import numpy as np

from .device import Circuit, DeviceFacts, Element, Param, Port
from .optimize import Goal, optimize

Part = tuple[str, str, str, float]  # kind, node, node, value
FIXED = ("0", "in", "out")
MOST_INNER_NODES = 7  # the canonical form tries all orders of the nodes that remain after reduction


@dataclass
class Found:
    parts: tuple[Part, ...]
    margin: float
    key: str
    history: tuple[str, ...]  # changes from the start to this circuit


def simplify(parts: Sequence[Part]) -> tuple[Part, ...]:
    """Without loose and shorted elements; equal kinds in parallel or in series become one."""
    parts = list(parts)
    while True:
        parts = [p for p in parts if p[1] != p[2]]
        at: dict[str, list[int]] = {}
        for i, (_, a, b, _) in enumerate(parts):
            at.setdefault(a, []).append(i)
            at.setdefault(b, []).append(i)
        loose = next((v[0] for n, v in at.items() if n not in FIXED and len(v) == 1), None)
        if loose is not None:
            del parts[loose]
            continue
        pair = next(((i, j) for i, j in itertools.combinations(range(len(parts)), 2)
                     if parts[i][0] == parts[j][0] and set(parts[i][1:3]) == set(parts[j][1:3])), None)
        if pair:
            i, j = pair
            kind, a, b, x = parts[i]
            y = parts.pop(j)[3]
            parts[i] = (kind, a, b, x + y if kind == "C" else x * y / (x + y))
            continue
        middle = next((n for n, v in at.items() if n not in FIXED and len(v) == 2 and parts[v[0]][0] == parts[v[1]][0]), None)
        if middle is None:
            break
        i, j = at[middle]
        ends = [n for k in (i, j) for n in parts[k][1:3] if n != middle]
        kind, x, y = parts[i][0], parts[i][3], parts[j][3]
        parts[i] = (kind, *ends, x + y if kind == "L" else x * y / (x + y))
        del parts[j]
    reached, grew = {"in"}, True  # through the elements, but not through the ground
    while grew:
        more = {n for _, a, b, _ in parts for n in (a, b) if {a, b} & (reached - {"0"})}
        grew, reached = not more <= reached, reached | more
    return tuple(parts) if "out" in reached and all(p[1] in reached or p[2] in reached for p in parts) else ()


def canonical(parts: Sequence[Part], symmetric: bool = True) -> str:
    """The same text for circuits with the same connections, whatever the names, the order and the order in a series
    branch. `symmetric`: the input and the output may be exchanged. Values do not matter."""
    edges = [(kind, *sorted((a, b))) for kind, a, b, _ in parts]

    def join(sign: str, labels: list[str]) -> str:
        inside = [x for label in labels for x in (_split(label[2:-1]) if label.startswith(sign + "(") else [label])]
        return f"{sign}({','.join(sorted(inside))})"
    while True:
        groups: dict[tuple, list[str]] = {}
        for label, a, b in edges:
            groups.setdefault((a, b), []).append(label)
        edges = [(v[0] if len(v) == 1 else join("p", v), *k) for k, v in groups.items()]
        uses: dict[str, list[tuple]] = {}
        for e in edges:
            for n in e[1:]:
                uses.setdefault(n, []).append(e)
        middle = next((n for n, v in uses.items() if n not in FIXED and len(v) == 2), None)
        if middle is None:
            break
        first, second = uses[middle]
        ends = sorted(n for e in (first, second) for n in e[1:] if n != middle)
        edges = [e for e in edges if e not in (first, second)] + [(join("s", [first[0], second[0]]), *ends)]
        edges = [e for e in edges if e[1] != e[2]]
    inner = sorted({n for e in edges for n in e[1:]} - set(FIXED))
    texts = []
    for ports in ({"in": "in", "out": "out"}, {"in": "out", "out": "in"})[:2 if symmetric else 1]:
        for order in itertools.permutations(range(len(inner))):
            names = {"0": "0", **ports, **{n: str(k + 1) for n, k in zip(inner, order)}}
            texts.append(" ".join(sorted(f"{label}:{'-'.join(sorted((names[a], names[b])))}" for label, a, b in edges)))
    return min(texts)


def _split(text: str) -> list[str]:
    """At the commas outside of parentheses."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch == "(") - (ch == ")")
        if ch == "," and not depth:
            out.append(text[start:i])
            start = i + 1
    return [*out, text[start:]]


def mutate(parts: Sequence[Part], rng: np.random.Generator, w: float, ohm: float) -> tuple[tuple[Part, ...], str]:
    """One random change of the connections and its description. A new element has a weak effect at the angular frequency
    `w`, so that the child begins near its parent."""
    parts = list(parts)
    nodes = sorted({n for p in parts for n in p[1:3]} | set(FIXED))
    free = next(str(k) for k in itertools.count(1) if str(k) not in nodes)
    kind = str(rng.choice(["L", "C"]))
    what = str(rng.choice(["bridge", "insert", "trap", "remove", "short", "swap"], p=[0.22, 0.26, 0.2, 0.11, 0.11, 0.1]))
    if what == "bridge":
        a, b = map(str, rng.choice(nodes, 2, replace=False))
        parts.append((kind, a, b, 0.3 / (w * ohm) if kind == "C" else 3 * ohm / w))
        return simplify(parts), f"{kind} between {a} and {b}"
    if what == "insert":  # some elements of a node move behind a new element
        node = str(rng.choice(nodes))
        here = [i for i, p in enumerate(parts) if node in p[1:3]]
        moved = [i for i in here if rng.random() < 0.5] or ([int(rng.choice(here))] if here else [])
        for i in moved:
            k, a, b, v = parts[i]
            parts[i] = (k, free if a == node else a, free if b == node else b, v)
        parts.append((kind, node, free, 0.3 * ohm / w if kind == "L" else 3 / (w * ohm)))
        return simplify(parts), f"{kind} in series at {node}"
    if what == "trap":  # both make a zero of transmission, here at twice the frequency
        if rng.random() < 0.5:
            node = str(rng.choice([n for n in nodes if n != "0"]))
            parts += [("C", "0", free, 0.3 / (w * ohm)), ("L", free, node, ohm / (4 * w * 0.3))]
            return simplify(parts), f"series trap from {node} to the ground"
        i = int(rng.integers(len(parts)))
        old, a, b, v = parts[i]
        other = "C" if old == "L" else "L"
        parts.append((other, a, b, 1 / (4 * w * w * v)))
        return simplify(parts), f"{old} {a}-{b} becomes a parallel trap"
    i = int(rng.integers(len(parts)))
    old, a, b, v = parts[i]
    if what == "swap":
        parts[i] = ("C" if old == "L" else "L", a, b, 1 / (w * w * v))
        return simplify(parts), f"{old} {a}-{b} becomes {parts[i][0]}"
    del parts[i]
    if what == "short":
        if a in FIXED and b in FIXED:
            return (), "short between terminals"
        keep, gone = (a, b) if b not in FIXED else (b, a)
        parts = [(k, keep if p == gone else p, keep if q == gone else q, x) for k, p, q, x in parts]
    return simplify(parts), f"{old} {a}-{b} {'shorted' if what == 'short' else 'removed'}"


def to_facts(parts: Sequence[Part], ohms: tuple[float, float], name: str = "generated") -> DeviceFacts:
    count = {"L": 0, "C": 0}
    elements = []
    for kind, a, b, value in parts:
        count[kind] += 1
        elements.append(Element(name=f"{kind}{count[kind]}", kind=kind, nodes=[a, b], params=[Param(name=kind, value=float(value))]))
    return DeviceFacts(name=name, ports=[Port(name="in", node="in", ohm=ohms[0]), Port(name="out", node="out", ohm=ohms[1])],
                       circuit=Circuit(completeness="full", elements=elements))


def from_facts(facts: DeviceFacts) -> tuple[Part, ...]:
    """The start for `evolve` from a card. L and C only."""
    ports = {p.name: p for p in facts.ports}
    if facts.circuit.completeness != "full" or any(e.kind not in "LC" for e in facts.circuit.elements):
        raise ValueError("only a full circuit of L and C can be evolved")
    if any(ports[n].node_minus != "0" for n in ("in", "out")):
        raise ValueError("the ports must be against the ground")
    nodes = {n for e in facts.circuit.elements for n in e.nodes} - {"0", ports["in"].node, ports["out"].node}
    names = {"0": "0", ports["in"].node: "in", ports["out"].node: "out", **{n: str(k) for k, n in enumerate(sorted(nodes), 1)}}
    return tuple((e.kind, *(names[n] for n in e.nodes), e.params[0].value) for e in facts.circuit.elements)


def _measure(task) -> tuple[tuple[Part, ...], float, float]:
    """Optimizes the values of one circuit; runs in another process."""
    parts, goals, ohms, limits, effort, loss = task
    start = time.perf_counter()
    try:
        fit = optimize(to_facts(parts, ohms), goals, span=1e6, limits=limits, rounds=effort, steps=effort, tied=False, **loss)
    except np.linalg.LinAlgError:  # an exact resonance without loss
        return parts, -1e3, time.perf_counter() - start
    values = [e.params[0].value for e in fit.facts.circuit.elements]
    return tuple((*p[:3], v) for p, v in zip(parts, values)), fit.margin, time.perf_counter() - start


def evolve(goals: Sequence[Goal], start: Sequence[Sequence[Part]] | None = None, ohms: tuple[float, float] = (50, 50),
           most_elements: int = 9, tries: int = 400, keep: int = 4, batch: int = 24, seed: int = 0,
           limits: Mapping[str, tuple[float, float]] | None = None, pool: Executor | None = None,
           journal: Callable[[dict], None] | None = None, effort: int = 12, **loss) -> dict[int, Found]:
    """The best circuit for every number of elements, after `tries` circuits. `keep`: circuits of one size that may have
    children. `limits` as in `optimize`; without them the reactances at the band edge stay within 1/50 and 50 times
    the port impedance. `pool`: a process pool; the result does not depend on it. `journal` gets a dict per try."""
    band = [g for g in goals if g.what != "rejection"]
    if not band:
        raise ValueError("the mask has no passband")
    w, ohm = 2 * np.pi * max(g.stop for g in band), float(np.sqrt(ohms[0] * ohms[1]))
    limits = limits or {"L": (ohm / w / 50, ohm / w * 50), "C": (1 / (ohm * w) / 50, 1 / (ohm * w) * 50)}
    start = start or [[("L", "in", "out", ohm / w)], [("C", "in", "out", 1 / (ohm * w))]]
    rng, symmetric = np.random.default_rng(seed), ohms[0] == ohms[1]
    niches: dict[int, list[Found]] = {}
    seen: set[str] = set()

    def run(children: list[tuple[tuple[Part, ...], str, tuple[str, ...], Found | None]]) -> None:
        tasks = [(parts, goals, ohms, limits, effort, loss) for parts, *_ in children]
        for (parts, key, history, parent), (tuned, margin, seconds) in zip(children, (pool.map if pool else map)(_measure, tasks)):
            niche = niches.setdefault(len(parts), [])
            niche.append(Found(tuned, margin, key, history))
            niche.sort(key=lambda f: -f.margin)
            del niche[keep:]
            if journal:
                journal({"before": parent and parent.key, "margin_before": parent and parent.margin, "change": history[-1] if history else None,
                         "after": key, "margin": margin, "parts": tuned, "seconds": round(seconds, 3), "goals": [asdict(g) for g in goals],
                         "ohms": ohms, "loss": loss, "reason": "random"})

    first = []
    for parts in start:
        parts = simplify(parts)
        key = canonical(parts, symmetric) if parts else ""
        if key and key not in seen:
            seen.add(key)
            first.append((parts, key, (), None))
    if not first:
        raise ValueError("the start does not connect the input to the output")
    run(first)
    idle = 0
    while len(seen) < tries and idle < 20:
        children = []
        for _ in range(50 * batch):
            if len(children) >= min(batch, tries - len(seen)):
                break
            niche = niches[int(rng.choice(list(niches)))]
            parent = niche[int(rng.integers(len(niche)))]
            parts, history = parent.parts, parent.history
            for _ in range(1 + int(rng.random() < 0.35)):
                if parts:
                    parts, change = mutate(parts, rng, w, ohm)
                    history = (*history, change)
            inner = {n for p in parts for n in p[1:3]} - set(FIXED)
            if not parts or len(parts) > most_elements or len(inner) > MOST_INNER_NODES:
                continue
            key = canonical(parts, symmetric)
            if key not in seen:
                seen.add(key)
                children.append((parts, key, history, parent))
        idle = 0 if children else idle + 1
        run(children)
    return {n: niches[n][0] for n in sorted(niches)}


def file_journal(path) -> Callable[[dict], None]:
    """Appends every try as a line of JSON."""
    def write(entry: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return write
