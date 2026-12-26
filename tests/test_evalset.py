import pytest

from article_rag import evalset
from article_rag.parse import Element, Section


def section(level, number, title, text, kind="body"):
    return Section(level=level, number=number, title=title, page=1, kind=kind,
                   elements=[Element("paragraph", text, 1, 1, None)])


@pytest.fixture
def articles(tmp_path, monkeypatch):
    (tmp_path / "x_paper.pdf").write_bytes(b"")
    sections = [section(1, "II", "Design", "Loss is 1.3 dB."), section(2, "A", "Layout", "Loss is 21.3 dB."),
                section(1, None, "References", "Loss is 1.3 dB, graphene", "references")]
    monkeypatch.setattr(evalset, "_parsed", lambda path: sections)
    return tmp_path


def test_targets_by_phrase_and_number(articles):
    # 21.3 dB is not 1.3 dB, and references do not count
    assert [t.title for t in evalset._targets(articles, {"source": "x_", "key": "1.3 dB"})] == ["II Design"]
    assert [t.title for t in evalset._targets(articles, {"source": "x_", "section": "II.A"})] == ["II.A Layout"]
    assert len(evalset._targets(articles, {"source": "x_", "section": "II"})) == 2


def test_missing_target_is_an_error(articles):
    with pytest.raises(ValueError):
        evalset._targets(articles, {"source": "x_", "key": "no such phrase"})


def test_mentions_ignore_references(articles):
    assert evalset.mentions(articles, ["graphene"]) == []
