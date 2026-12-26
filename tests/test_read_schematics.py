import importlib.util
from pathlib import Path

from article_rag import cards
from article_rag.device import Circuit, Element, Evidence, Param, Port
from article_rag.profiles.filters import ArticleFacts, FilterFacts

spec = importlib.util.spec_from_file_location("read_schematics", Path(__file__).parents[1] / "scripts/read_schematics.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def found(value=1e-9, quote="Fig. 8. Coupled ladder"):
    coil = Element(name="L1", kind="L", nodes=["a", "b"], params=[Param(name="L", value=value)])
    return script.Schematic(filter=1, caption=Evidence(field="", page=1, quote=quote), ports=[Port(name="in", node="a"), Port(name="out", node="b")],
                            circuit=Circuit(completeness="full", elements=[coil]))


def test_circuit_is_put_into_a_copy_of_the_card():
    card = cards.from_article("arxiv:1", ArticleFacts(filters=[FilterFacts(name="x", ports=[Port(name="in"), Port(name="bias", role="supply")])]), "m")[0]
    pages = ["text", "Fig. 8. Coupled ladder filter"]
    new, wrong = script.merged(card, found(), pages)
    assert wrong == [] and [p.name for p in new.facts.ports] == ["in", "out", "bias"]
    assert [(e.field, e.page) for e in new.facts.evidence] == [("circuit", 2)]
    assert card.facts.circuit.completeness == "none" and len(card.facts.ports) == 2


def test_wrong_value_and_strange_caption_are_reported():
    card = cards.from_article("arxiv:1", ArticleFacts(filters=[FilterFacts(name="x")]), "m")[0]
    wrong = script.merged(card, found(value=-1e-9, quote="never printed"), ["text"])[1]
    assert any("not positive" in w for w in wrong) and any("caption not found" in w for w in wrong)
