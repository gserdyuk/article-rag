import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from article_rag import cards
from article_rag.device import Quote
from article_rag.profiles.filters import ArticleFacts, FilterFacts, FilterResult

spec = importlib.util.spec_from_file_location("extract_cards", Path(__file__).parents[1] / "scripts/extract_cards.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)
DOC = "public/filters/2110.04118v1_x.pdf"


def facts(quote="loss is 2 dB", page=1):
    result = FilterResult(quantity="insertion_loss", value=2, unit="dB", basis="measured", evidence=[Quote(page=page, quote=quote)])
    return FilterFacts(name="x", results=[result])


def answer(*filters, stop="end_turn"):
    return NS(stop_reason=stop, usage=NS(input_tokens=1000, output_tokens=1000),
              content=[NS(type="text", text=ArticleFacts(filters=list(filters)).model_dump_json())])


def test_page_is_corrected_and_a_strange_quote_is_reported():
    good, bad = facts(page=1), facts(quote="never said")
    pages = ["nothing", "the loss is 2 dB here"]
    assert script.check(good, pages) == [] and good.results[0].evidence[0].page == 2
    assert "quote not found" in script.check(bad, pages)[0]


def test_answer_is_saved_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(script.extract, "read_pages", lambda path: ["the loss is 2 dB here"])
    assert script.take(tmp_path, DOC, answer(facts()), 0.5) == pytest.approx(0.012)
    card = cards.load(tmp_path)["arxiv:2110.04118#1"]
    assert card.origin.filled_by == script.extract.MODEL and card.check.status == "unchecked"
    with pytest.raises(FileExistsError):
        script.take(tmp_path, DOC, answer(facts()), 0.5)


def test_cut_off_answer_is_kept_but_makes_no_card(tmp_path):
    script.take(tmp_path, DOC, answer(stop="max_tokens"), 1.0)
    assert json.loads((tmp_path / "raw/arxiv-2110.04118.json").read_text()) == {"filters": []}
    assert not list(tmp_path.glob("*.json"))
