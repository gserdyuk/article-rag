import pytest
from pydantic import ValidationError

from article_rag.cards import ROOT, Card, Origin, cards_dir, from_article, load, save
from article_rag.device import DeviceFacts, problems
from article_rag.profiles.filters import ArticleFacts, FilterFacts

FACTS = FilterFacts(name="x", order=3)


def test_origin_must_be_explained():
    Origin(kind="synthesized")
    Origin(kind="other", note="measured in our lab")
    for bad in ({"kind": "published"}, {"kind": "mutation"}, {"kind": "optimized", "note": "for loss"},
                {"kind": "other"}, {"kind": "other", "note": " "}, {"kind": "guess"}):
        with pytest.raises(ValidationError):
            Origin(**bad)


def test_cards_survive_files_and_are_not_overwritten(tmp_path):
    cards = from_article("arxiv:2110.04118", ArticleFacts(filters=[FACTS, FACTS]))
    path = save(tmp_path, "arxiv:2110.04118", cards)
    child = Card(id="m1", origin=Origin(kind="mutation", parent=cards[0].id, note="one resonator added"), facts=FACTS)
    save(tmp_path, "mutations", [child])
    assert path.name == "arxiv-2110.04118.json"
    assert load(tmp_path) == {c.id: c for c in [*cards, child]}
    with pytest.raises(FileExistsError):
        save(tmp_path, "arxiv:2110.04118", cards)


def test_new_cards_go_to_the_configured_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTICLE_RAG_CARDS", str(tmp_path))
    assert cards_dir() == (tmp_path / "filters").resolve()
    assert cards_dir("amplifiers").name == "amplifiers"
    monkeypatch.setenv("ARTICLE_RAG_CARDS", "")  # not set: a folder that git ignores
    assert cards_dir() == ROOT / "data" / "cards" / "filters"


def test_examples_match_the_format():
    cards = load(ROOT / "cards")
    assert len(cards) > 1 and not any(problems(c.facts) for c in cards.values())


def test_kind_and_format_are_checked():
    origin = {"kind": "synthesized"}
    good = Card(id="a", origin=origin, facts=FACTS).model_dump()
    assert good["kind"] == "filter" and good["facts"]["order"] == 3  # fields of the kind are not lost
    assert type(Card.model_validate(good).facts) is FilterFacts
    for bad in (good | {"kind": "amplifier"}, {k: v for k, v in good.items() if k != "format"}):
        with pytest.raises(ValidationError):
            Card.model_validate(bad)
    with pytest.raises(ValidationError):
        Card(id="a", origin=origin, facts=DeviceFacts(name="x"))
