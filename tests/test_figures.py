import pytest

from article_rag import figures
from article_rag.answer import show
from article_rag.figures import Figures
from article_rag.store import ArticleStore
from test_answer import Claude, ask, reply
from test_passages import lines, text
from test_store import Embedder
from test_passages import library

PAGE = [(110, 10, "I. INTRODUCTION"), *lines(125, text(16, "Hairpin filter")),
        (300, 10, "Fig. 1. Sketch of the hairpin filter."), (340, 10, "II. DESIGN"), *lines(355, text(16, "Coupling matrix"))]
SEEN = Figures(figures=[
    {"label": "FIG. 1", "kind": "drawing", "description": "The narrow section touches the lower wall.",
     "readings": [{"what": "gap", "value": "0.3 mm", "approximate": True}]},
    {"label": "Fig. 7", "kind": "plot", "description": "Invented.", "readings": []}])


@pytest.fixture
def read(tmp_path):
    store = library(tmp_path, PAGE)
    path = next((tmp_path / "articles").rglob("*.pdf"))
    found, cost = figures.read(path, ask=lambda image, captions: (SEEN, 0.02))
    figures.save(tmp_path / "figures", path, found)
    return store, tmp_path, found, cost


def test_only_captioned_figures_are_kept(read):
    _, _, found, cost = read
    assert [(f["label"], f["page"]) for f in found] == [("FIG. 1", 1)] and cost == 0.02


def test_new_readings_reindex_only_their_file_and_become_searchable(read):
    store, folder, _, _ = read
    assert not store.sync(folder / "articles", folder / "figures").unchanged
    assert store.sync(folder / "articles", folder / "figures").unchanged
    row = store.db.execute("SELECT * FROM element WHERE type = 'figure'").fetchone()
    before = store.db.execute("SELECT type FROM element WHERE section_id = ? AND ord = ?", (row["section_id"], row["ord"] - 1))
    assert before.fetchone()["type"] == "caption" and "Fig. 1: gap: about 0.3 mm." in row["text"]
    assert any("touches the lower wall" in h.chunk.text for h in store.search("narrow section touches lower wall", k=3))


def test_a_reading_is_not_shown_as_a_quote(read):
    store, folder, _, _ = read
    store.sync(folder / "articles", folder / "figures")
    a = ask(store, Claude(reply("narrow section touches the lower wall", more=["Hairpin filter number 0 is described"])))
    drawn, printed = [refs[0] for _, refs in a.statements]
    assert (drawn.figure, printed.figure) == ("Fig. 1", None)
    assert "Read from the image of Fig. 1: narrow" in show(a) and "“narrow" not in show(a)


def test_page_is_not_larger_than_the_model_sees(tmp_path):
    import math
    import pymupdf
    page = pymupdf.open().new_page(width=612, height=792)
    p = pymupdf.Pixmap(figures.page_image(page))
    used = math.ceil(p.width / 28) * math.ceil(p.height / 28)
    assert 0.9 * figures.MAX_TOKENS < used <= figures.MAX_TOKENS and max(p.width, p.height) <= figures.MAX_EDGE
