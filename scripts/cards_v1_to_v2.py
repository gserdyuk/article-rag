"""One-off: cards of format 1 (one card per result) -> format 2 (one card per device). No requests to Claude.

    python scripts/cards_v1_to_v2.py OLD_FOLDER NEW_FOLDER

Which old cards describe the same device is a decision of a person, it is written in SAME below.
The new card keeps the id of the first old one, so ids that were given out never change their meaning."""
import json
import sys
from pathlib import Path

from article_rag.cards import Card, Check, Origin, save
from article_rag.circuit import s21
from article_rag.device import (Circuit, Discrepancy, Element, Evidence, Material, Model, Param, Port, Quote,
                                Realization, Statement, problems)
from article_rag.profiles.filters import Branch, FilterFacts, FilterResult, ladder_s21

FILLED_BY = "claude-opus-5-6"  # extract.MODEL when the cards were made
SAME = {
    "arxiv:2110.04118#1": ("Parallel-coupled line bandpass filter, FR4", [1, 2, 3]),
    "arxiv:2110.04118#4": ("Multilayer hairpin bandpass filter, FR4", [4]),
    "arxiv:2110.04118#5": ("Parallel-coupled line bandpass filter, RO3003", [5, 6]),
    "arxiv:2110.04118#7": ("Multilayer hairpin bandpass filter, RO3003", [7]),
    "arxiv:2606.29790#8": ("7.5 GHz scaled model BPF", [8, 9]),
}
MODELS = {  # by old number: name, analysis
    "arxiv:2110.04118": {1: ("ADS", "ac"), 2: ("CST", "electromagnetic"), 4: ("CST", "electromagnetic"),
                         5: ("ADS", "ac"), 6: ("CST", "electromagnetic"), 7: ("CST", "electromagnetic")},
    "arxiv:2606.29790": {1: ("ideal circuit", "ac"), 2: ("ideal circuit", "ac"), 3: ("ideal circuit", "ac"),
                         4: ("Sonnet", "electromagnetic"), 5: ("Sonnet", "electromagnetic"),
                         6: ("Sonnet", "electromagnetic"), 9: ("HFSS", "electromagnetic")},
}
# The ideal circuits were calculated with circuit.s21; the article states a ripple of 0.2 dB (13.5 dB return loss).
CHECKED = {
    f"arxiv:2606.29790#{n}": Check(status="calculated", note=(
        f"lossless circuit, equal-ripple band: center {f0} GHz (stated {f0_stated}), width {bw} GHz (stated "
        f"{bw_stated}), ripple up to {ripple} dB (stated 0.2)"))
    for n, f0, f0_stated, bw, bw_stated, ripple in (
        (1, 148.4, 150, 45.1, 45, 0.23), (2, 219.2, 220, 39.7, 40, 0.18), (3, 269.2, 270, 39.8, 40, 0.23))}
AT_LEAST = {("arxiv:2606.29790", n, "return_loss") for n in (4, 5, 6)}  # "greater than 9 dB"
RESULTS = {"f0_hz": ("center_frequency", "Hz"), "fbw": ("fractional_bandwidth", "1"),
           "insertion_loss_db": ("insertion_loss", "dB"), "return_loss_db": ("return_loss", "dB"),
           "unloaded_q": ("unloaded_q", "1")}
FIELDS = {"basis": "results", "response": "response", "order": "order", "technology": "realization.technology",
          "topology": "realization.layout", "elements": "circuit", "dimensions": "realization.dimensions",
          "materials": "realization.materials", "source_ohm": "ports", "load_ohm": "ports"}


def unique(items: list) -> list:
    return [x for n, x in enumerate(items) if x not in items[:n]]


def one(values: list, what: str):
    values = unique([v for v in values if v is not None])
    if len(values) > 1:
        raise ValueError(f"{what}: {values}, these are different devices")
    return values[0] if values else None


def ladder(elements: list[dict]) -> tuple[Circuit, str | None, str | None]:
    """A list of ladder branches -> connections between named nodes."""
    if not elements:
        return Circuit(), None, None
    node, out = 1, []
    for e in elements:
        if e["place"] not in ("series", "shunt"):
            raise ValueError(f"{e['name']}: not a ladder branch")
        nodes = [f"n{node}", f"n{node + 1}" if e["place"] == "series" else "0"]
        node += e["place"] == "series"
        out.append(Element(name=e["name"], kind=e["kind"], nodes=nodes, params=[Param(name=e["kind"], value=e["value"])]))
    return Circuit(completeness="full", elements=out), "n1", f"n{node}"


def convert(source: str, old: dict[int, dict]) -> list[Card]:
    joined = {n for key, (_, ns) in SAME.items() if key.startswith(source + "#") for n in ns}
    groups = [(name, ns) for key, (name, ns) in SAME.items() if key.startswith(source + "#")]
    groups += [(old[n]["facts"]["name"], [n]) for n in old if n not in joined]
    cards = []
    for name, numbers in sorted(groups, key=lambda g: g[1][0]):
        parts = {n: old[n]["facts"] for n in numbers}
        get = lambda field: one([p[field] for p in parts.values()], f"{source} {numbers} {field}")
        if any(p.get("discrepancies") for p in parts.values()):
            raise ValueError("format 1 discrepancies are not supported here")
        circuit, first, last = ladder(one([p["elements"] or None for p in parts.values()], "elements") or [])
        models, results, evidence = [], [], []
        for n, p in parts.items():
            label = MODELS[source].get(n)
            if label:
                models.append(Model(name=label[0], analysis=label[1], tool=None if label[0] == "ideal circuit" else label[0]))
            quotes = [(e["field"], Quote(page=e["page"], quote=e["quote"])) for e in p["evidence"]]
            for field, (quantity, unit) in RESULTS.items():
                if p[field] is not None:
                    results.append(FilterResult(
                        quantity=quantity, value=p[field], unit=unit, basis=p["basis"], model=label and label[0],
                        relation=">=" if (source, n, quantity) in AT_LEAST else "=",
                        evidence=[q for f, q in quotes if f == field]))
            evidence += [Evidence(field=FIELDS[f], page=q.page, quote=q.quote) for f, q in quotes if f not in RESULTS]
        dimensions = unique([{k: d[k] for k in ("symbol", "kind", "where", "value", "page")}
                             for p in parts.values() for d in p["dimensions"]])
        discrepancies = []
        for d in dimensions:
            twins = [t for t in dimensions if (t["symbol"], t["where"]) == (d["symbol"], d["where"])]
            if len(twins) > 1 and d is twins[0]:
                pages = {e.page: e.quote for e in evidence if e.field == "realization.dimensions"}
                discrepancies.append(Discrepancy(
                    field=f"realization.dimensions: {d['symbol']}", used=f"{d['value'] * 1e3:g} mm",
                    reason="stated first, for the design; the other value is given for the measured sample",
                    statements=[Statement(value=f"{t['value'] * 1e3:g} mm", page=t["page"], quote=pages[t["page"]])
                                for t in twins]))
                dimensions = [t for t in dimensions if t is d or t not in twins]
        facts = FilterFacts(
            name=name, response=get("response"), order=get("order"), circuit=circuit,
            ports=[Port(name="in", ohm=get("source_ohm"), node=first), Port(name="out", ohm=get("load_ohm"), node=last)],
            realization=Realization(
                technology=get("technology"), layout=get("topology"), dimensions=dimensions,
                materials=unique([Material(**m) for p in parts.values() for m in p["materials"]])),
            models=unique(models), results=results, discrepancies=discrepancies, evidence=unique(evidence))
        cards.append(Card(id=f"{source}#{numbers[0]}", origin=Origin(**old[numbers[0]]["origin"], filled_by=FILLED_BY),
                          check=CHECKED.get(f"{source}#{numbers[0]}", Check()), facts=facts))
    return cards


def verify(old: dict[int, dict], cards: list[Card]) -> None:
    """Nothing is lost, and the new circuit has the response of the old ladder."""
    import numpy as np

    for field, (quantity, _) in RESULTS.items():
        before = sorted(c["facts"][field] for c in old.values() if c["facts"][field] is not None)
        if before != sorted(r.value for c in cards for r in c.facts.find(quantity)):
            raise ValueError(f"{field}: values are lost")
    quotes = {(e["page"], e["quote"]) for c in old.values() for e in c["facts"]["evidence"]}
    if quotes != {(e.page, e.quote) for c in cards for e in [*c.facts.evidence, *(q for r in c.facts.results for q in r.evidence)]}:
        raise ValueError("quotes are lost")
    for c in cards:
        if bad := problems(c.facts):
            raise ValueError(f"{c.id}: {bad}")
        if c.facts.circuit.elements:
            p = old[int(c.id.split("#")[1])]["facts"]
            f = np.linspace(0.5, 1.5, 201) * p["f0_hz"]
            branches = [Branch(e["place"], e["kind"], e["value"]) for e in p["elements"]]
            if not np.allclose(s21(c.facts, f), ladder_s21(branches, f, p["source_ohm"], p["load_ohm"]), atol=1e-9):
                raise ValueError(f"{c.id}: the circuit has changed")


def main(old_folder: Path, new_folder: Path) -> None:
    for path in sorted(old_folder.glob("*.json")):
        items = json.loads(path.read_text(encoding="utf-8"))
        source = items[0]["origin"]["source"]
        old = {int(c["id"].split("#")[1]): c for c in items}
        cards = convert(source, old)
        verify(old, cards)
        print(save(new_folder, source, cards), f"{len(old)} -> {len(cards)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
