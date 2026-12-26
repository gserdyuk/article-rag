from article_rag.passages import LONG, find, split_parts
from article_rag.store import ArticleStore
from test_parse import make
from test_store import Embedder


def text(n, words):
    return " ".join(f"{words} number {i} is described here in detail." for i in range(n))


def lines(y, content, width=95):
    return [(y + 8 * i, 6, content[k:k + width]) for i, k in enumerate(range(0, len(content), width))]


def library(tmp_path, *pages, access="public"):
    folder = tmp_path / "articles" / access
    folder.mkdir(parents=True)
    make(folder / "a.pdf", *pages)
    store = ArticleStore(tmp_path / "db", Embedder())
    store.sync(tmp_path / "articles")
    return store


def test_returns_the_lowest_section_and_joins_hits(tmp_path):
    store = library(tmp_path, [
        (110, 10, "I. INTRODUCTION"), *lines(125, text(16, "General overview")),
        (300, 10, "II. DESIGN"), *lines(315, text(16, "Coupling matrix")),
        (480, 10, "A. Layout"), *lines(495, text(40, "Hairpin resonator")),
        (780, 10, "III. MEASUREMENTS")])
    found = find(store, "hairpin resonator")
    assert found[0].section == "II. DESIGN > A. Layout" and found[0].parts == 1
    assert "number 0 " in found[0].text and "number 39 " in found[0].text and "Coupling" not in found[0].text
    assert len(found[0].hits) > 1 and len({p.section_id for p in found}) == len(found)


def test_tiny_section_is_replaced_by_its_parent(tmp_path):
    store = library(tmp_path, [
        (110, 10, "I. INTRODUCTION"), *lines(125, text(16, "General overview")),
        (300, 10, "II. DESIGN"), *lines(315, text(16, "Coupling matrix")),
        (480, 10, "A. Layout"), (495, 10, "The hairpin resonator is folded twice."),
        (520, 10, "III. MEASUREMENTS")])
    best = find(store, "hairpin folded")[0]
    assert best.section == "II. DESIGN" and "Coupling" in best.text and "folded twice" in best.text
    assert best.chunk.section == "II. DESIGN > A. Layout"  # the citation stays exact


def test_parts_break_only_before_paragraphs_and_lose_nothing():
    e = lambda kind, n: {"type": kind, "text": "x" * n}
    body = [e("paragraph", 3000), e("paragraph", 2500), e("table", 2500), e("caption", 200), e("paragraph", 3000),
            e("paragraph", 3000), e("formula", 100), e("paragraph", 3000)]
    parts = split_parts(body)
    assert [x for p in parts for x in p] == body and len(parts) == 3
    assert all(p[0]["type"] == "paragraph" for p in parts)
    assert len(split_parts(body[:2])) == 1
    assert max(sum(len(x["text"]) for x in p) for p in parts) < 1.3 * LONG


def test_hidden_file_gives_no_passages(tmp_path):
    store = library(tmp_path, lines(110, text(16, "Hairpin resonator")), access="internal")
    assert find(store, "hairpin") == []
    assert find(store, "hairpin", ("internal",))
