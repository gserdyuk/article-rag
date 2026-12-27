import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from article_rag import answer, cards
from article_rag.answer import Answer, Reference
from article_rag.device import Model, Value
from article_rag.profiles import filter_charts as charts
from article_rag.profiles.filters import Coupling, FilterFacts, FilterRequirement, FilterResult

ROOT = Path(__file__).parents[1]


def card(**facts):
    return cards.Card(id="x#1", origin=cards.Origin(kind="published", source="x"), facts=FilterFacts(name="x", **facts))


def result(quantity, value, conditions="", **more):
    return FilterResult(quantity=quantity, value=value, unit="-", conditions=conditions, **{"basis": "measured"} | more)


@pytest.fixture
def app(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "cards", tmp_path / "filters")
    monkeypatch.setenv("ARTICLE_RAG_CARDS", str(tmp_path))
    return AppTest.from_file(str(ROOT / "src/article_rag/app.py"), default_timeout=60)


def test_page_opens_without_requests(app, monkeypatch):
    monkeypatch.setattr(answer, "answer_all", lambda *a, **k: pytest.fail("asked before a click"))
    app.run()
    assert not app.exception
    assert any("Filters: 12, articles: 2" in c.value for c in app.caption)


def test_answer_is_shown_as_plain_text(app):
    r = Reference("d", "A $T$", "I. Intro", 1, 3, "loss is *2* dB", "https://arxiv.org/pdf/1#page=3")
    a = Answer("q", "full", [("Loss ~2 dB, costs $5 and $6", [r, r])], 1, cost=0.03)
    app.session_state["history"] = [{"question": "q", "answer": a, "texts": {("d", 1): "whole section"}},
                                    {"question": "q2", "answer": Answer("q2"), "texts": {}}]
    app.run()
    assert not app.exception
    text = "\n".join(m.value for m in app.markdown)
    assert r"costs \$5 and \$6 \[1\]" in text and r"loss is \*2\* dB" in text and "arxiv.org/pdf/1#page=3" in text
    assert app.text[0].value == "whole section"
    assert "do not answer" in app.warning[0].value


def test_every_card_can_be_chosen(app):
    app.run()
    for option in range(12):
        app.selectbox[1].select_index(option).run()
        assert not app.exception


def test_own_calculation_is_shown_apart_from_the_article(app, tmp_path):
    folder = tmp_path / "filters"
    c = card()
    c.simulations = [cards.Simulation(
        model=Model(name="2D", analysis="electromagnetic"), changed="er 2.55", curve="c.s2p", date="2026-12-26",
        results=[Value(quantity="bandwidth", value=1.2e8, unit="Hz")])]
    c.corrections = [cards.Correction(field="er", stated=3.55, actual=2.55, reason="misprint")]
    for old in folder.glob("*.json"):
        old.unlink()
    cards.save(folder, "x", [c])
    (folder / "c.s2p").write_text("# Hz S DB R 50\n1e9 -20 0 -0.1 0 -0.1 0 -20 0\n2e9 -9 0 -99 0 -99 0 -9 0\n")
    app.run()
    assert not app.exception
    assert any("Our calculation 1" in m.value and "Changed against the article" in m.value for m in app.markdown)
    assert "Error in the article" in app.warning[0].value
    curve = charts.touchstone(folder / "c.s2p")
    assert curve["dB"].tolist() == [-20, -9, -0.1, -80]
    assert cards.load(folder)["x#1"] == c


def test_loss_is_paired_with_the_bandwidth_of_the_same_state():
    c = card(results=[
        result("bandwidth", 100e6, "before tuning"), result("bandwidth", 200e6, "after tuning"),
        result("insertion_loss", 3, "after tuning, minimum in passband"),
        result("insertion_loss", 2, basis="simulated", model="HFSS")],
        requirements=[FilterRequirement(quantity="center_frequency", value=4e9, unit="Hz")])
    data, skipped = charts.bandwidth_and_loss([c])
    assert data[["bandwidth, %", "loss, dB"]].values.tolist() == [[5, 3]] and skipped == []
    lonely = card(results=[result("insertion_loss", 3)])
    assert charts.bandwidth_and_loss([lonely])[1] == ["x#1"]


def test_response_comes_from_the_circuit_or_the_couplings():
    loaded = cards.load(ROOT / "cards")
    data, bands, _, source, *_ = charts.response(loaded["arxiv:2606.29790#1"].facts)
    middle = data[data["frequency, GHz"].between(135, 165)]["S21, dB"]
    assert "circuit" in source and middle.min() > -0.5 and bands[0] == pytest.approx((127.5, 172.5))
    assert charts.response(loaded["arxiv:2110.04118#1"].facts) is None
    want = [FilterRequirement(quantity="center_frequency", value=1e9, unit="Hz"),
            FilterRequirement(quantity="bandwidth", value=1e7, unit="Hz")]
    one = [Coupling(a="S", b="1", value=1), Coupling(a="1", b="L", value=1)]
    data, _, _, source, *_ = charts.response(card(order=1, couplings=one, requirements=want).facts)
    assert "matrix" in source and data["S21, dB"].max() == pytest.approx(0, abs=1e-6)
    bad = [Coupling(a="S", b="7", value=1)]
    assert charts.response(card(order=1, couplings=bad, requirements=want).facts) is None


def test_every_quantity_has_a_name():
    from article_rag.profiles.filters import QUANTITIES
    assert charts.NAMES.keys() == QUANTITIES.keys() and set(charts.SHAPES) == set(charts.BASES.values())


@pytest.mark.parametrize("technology, name", [
    ("superconducting CPW, quasi-lumped element", "coplanar line"), ("multilayer microstrip", "microstrip"),
    ("evanescent mode rectangular waveguide", "waveguide"), ("lumped LC", "lumped L and C"),
    ("SAW", "other"), (None, "not stated")])
def test_family(technology, name):
    facts = FilterFacts(name="x")
    facts.realization.technology = technology
    assert charts.family(facts) == name


def test_quality_is_shown_from_the_file_and_missing_parts_do_not_break_it(app, tmp_path, monkeypatch):
    from article_rag import quality
    app.run()
    assert not app.exception
    shown = {m.label: m.value for m in app.metric}
    assert {"hit@5", "recall@5", "precision@5", "MRR", "Faithfulness", "Right refusals"} <= shown.keys()
    monkeypatch.setattr(quality, "load", lambda: {})
    app.run()
    assert not app.exception and not app.metric
    assert any("Not measured yet" in i.value for i in app.info)


def test_a_fresh_clone_shows_the_example_cards(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ARTICLE_RAG_CARDS", str(tmp_path / "nothing here"))
    app.run()
    assert not app.exception
    assert any("Filters: 12" in c.value for c in app.caption) and any("example cards" in c.value for c in app.caption)
