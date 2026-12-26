import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from article_rag import answer, cards
from article_rag.answer import Answer, Reference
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
    assert any("Фильтров: 12, статей: 2" in c.value for c in app.caption)


def test_answer_is_shown_as_plain_text(app):
    r = Reference("d", "A $T$", "I. Intro", 1, 3, "loss is *2* dB", "https://arxiv.org/pdf/1#page=3")
    a = Answer("q", "full", [("Потери ~2 дБ, стоит $5 и $6", [r, r])], 1, cost=0.03)
    app.session_state["history"] = [{"question": "q", "answer": a, "texts": {("d", 1): "whole section"}},
                                    {"question": "q2", "answer": Answer("q2"), "texts": {}}]
    app.run()
    assert not app.exception
    text = "\n".join(m.value for m in app.markdown)
    assert r"стоит \$5 и \$6 \[1\]" in text and r"loss is \*2\* dB" in text and "arxiv.org/pdf/1#page=3" in text
    assert app.text[0].value == "whole section"
    assert "нет ответа" in app.warning[0].value


def test_every_card_can_be_chosen(app):
    app.run()
    for option in range(12):
        app.selectbox[1].select_index(option).run()
        assert not app.exception


def test_loss_is_paired_with_the_bandwidth_of_the_same_state():
    c = card(results=[
        result("bandwidth", 100e6, "before tuning"), result("bandwidth", 200e6, "after tuning"),
        result("insertion_loss", 3, "after tuning, minimum in passband"),
        result("insertion_loss", 2, basis="simulated", model="HFSS")],
        requirements=[FilterRequirement(quantity="center_frequency", value=4e9, unit="Hz")])
    data, skipped = charts.bandwidth_and_loss([c])
    assert data[["полоса, %", "потери, дБ"]].values.tolist() == [[5, 3]] and skipped == []
    lonely = card(results=[result("insertion_loss", 3)])
    assert charts.bandwidth_and_loss([lonely])[1] == ["x#1"]


def test_response_comes_from_the_circuit_or_the_couplings():
    loaded = cards.load(ROOT / "cards")
    data, band, source = charts.response(loaded["arxiv:2606.29790#1"].facts)
    middle = data[data["частота, ГГц"].between(135, 165)]["S21, дБ"]
    assert "схема" in source and middle.min() > -0.5 and band == pytest.approx((127.5, 172.5))
    assert charts.response(loaded["arxiv:2110.04118#1"].facts) is None
    want = [FilterRequirement(quantity="center_frequency", value=1e9, unit="Hz"),
            FilterRequirement(quantity="bandwidth", value=1e7, unit="Hz")]
    one = [Coupling(a="S", b="1", value=1), Coupling(a="1", b="L", value=1)]
    data, _, source = charts.response(card(order=1, couplings=one, requirements=want).facts)
    assert "матрица" in source and data["S21, дБ"].max() == pytest.approx(0, abs=1e-6)
    bad = [Coupling(a="S", b="7", value=1)]
    assert charts.response(card(order=1, couplings=bad, requirements=want).facts) is None


def test_every_quantity_has_a_name():
    from article_rag.profiles.filters import QUANTITIES
    assert charts.NAMES.keys() == QUANTITIES.keys() and set(charts.SHAPES) == set(charts.BASES.values())


@pytest.mark.parametrize("technology, name", [
    ("superconducting CPW, quasi-lumped element", "копланарная линия"), ("multilayer microstrip", "микрополосок"),
    ("evanescent mode rectangular waveguide", "волновод"), ("lumped LC", "сосредоточенные L и C"),
    ("SAW", "другое"), (None, "не указано")])
def test_family(technology, name):
    facts = FilterFacts(name="x")
    facts.realization.technology = technology
    assert charts.family(facts) == name
