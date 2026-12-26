import pytest
from pydantic import ValidationError

from article_rag.cards import Card, Origin, from_article, load, save
from article_rag.profiles.filters import ArticleFacts, FilterFacts

FACTS = FilterFacts(name="x", basis="simulated", evidence=[], fbw=0.05)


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
