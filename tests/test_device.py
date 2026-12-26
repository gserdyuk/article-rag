import numpy as np
import pytest
from anthropic import transform_schema

from article_rag.circuit import s21
from article_rag.device import Circuit, Element, Param, Port, Quote, problems
from article_rag.profiles.filters import ArticleFacts, Branch, FilterFacts, FilterResult, ladder_s21


def part(name, kind, a, b, value):
    return Element(name=name, kind=kind, nodes=[a, b], params=[Param(name=kind, value=value)])


def lowpass(**changes):
    elements = [part("C1", "C", "a", "0", 3.183e-12), part("L2", "L", "a", "b", 15.92e-9), part("C3", "C", "b", "0", 3.183e-12)]
    return FilterFacts(**{"name": "x", "ports": [Port(name="in", ohm=50, node="a"), Port(name="out", ohm=75, node="b")],
                          "circuit": Circuit(completeness="full", elements=elements)} | changes)


def test_nodal_analysis_agrees_with_the_ladder():
    f = np.linspace(0.1e9, 3e9, 30)
    branches = [Branch("shunt", "C", 3.183e-12), Branch("series", "L", 15.92e-9), Branch("shunt", "C", 3.183e-12)]
    assert problems(lowpass()) == []
    assert np.allclose(s21(lowpass(), f), ladder_s21(branches, f, 50, 75))


def test_series_resistor_against_closed_form():
    facts = lowpass(circuit=Circuit(completeness="full", elements=[part("R1", "R", "a", "b", 25)]))
    assert s21(facts, 1e9)[0] == pytest.approx(2 * np.sqrt(50 * 75) / 150)


def test_incomplete_circuit_is_not_calculated():
    facts = lowpass()
    facts.circuit.completeness = "partial"
    with pytest.raises(ValueError):
        s21(facts, 1e9)


def test_problems_are_reported():
    facts = lowpass(results=[FilterResult(quantity="insertion_loss", value=1, unit="%", basis="simulated", model="ADS")])
    facts.circuit.elements += [part("C3", "C", "z", "0", 1e-12), Element(name="T1", kind="line", nodes=["a", "b"])]
    text = "\n".join(problems(facts))
    for expected in ("2 elements are called C3", "node z", "T1 has no deg, f, z0", "must be in 'dB'", "no model ADS", "no evidence"):
        assert expected in text


def test_one_card_keeps_measurement_and_simulation():
    q = [Quote(page=1, quote="x")]
    facts = FilterFacts(name="x", results=[
        FilterResult(quantity="return_loss", value=9, unit="dB", relation=">=", basis=b, evidence=q) for b in ("measured", "simulated")])
    assert problems(facts) == [] and len(facts.find("return_loss")) == 2
    assert facts.find("return_loss", "measured")[0].relation == ">="


def test_llm_must_mention_every_field():
    schema = transform_schema(ArticleFacts)
    for name, d in schema["$defs"].items():
        assert set(d["required"]) == set(d["properties"]), name
