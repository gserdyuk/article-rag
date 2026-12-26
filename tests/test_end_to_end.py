from pathlib import Path

import pytest

from article_rag.store import ArticleStore
from test_store import pdf

MODEL = Path("data/models/bge-m3")


@pytest.mark.skipif(not (MODEL / "model.onnx_data").exists(), reason="BGE-M3 is not downloaded")
def test_russian_question_returns_english_page(tmp_path):
    from article_rag.embed import BgeM3

    art = tmp_path / "articles"
    pdf(art / "public/a.pdf", "Acknowledgements and funding.", "Narrower bandwidth increases insertion loss.")
    pdf(art / "public/b.pdf", "PIN diodes switch the resonators between two bands.")
    store = ArticleStore(tmp_path / "db", BgeM3(MODEL))
    store.sync(art)
    hit = store.search("Почему в узкой полосе растут потери?")[0].chunk
    assert (hit.doc, hit.page) == ("public/a.pdf", 2)
