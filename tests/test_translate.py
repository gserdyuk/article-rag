from article_rag.store import ArticleStore
from article_rag.translate import Translator, is_english
from test_store import Embedder, pdf


def test_english_question_is_not_sent():
    def fail(q):
        raise AssertionError("must not be called")

    assert Translator.__call__(Translator(__import__("pathlib").Path("no-such-file"), fail), "Q of 50 Ω, Δf 5 µm?") == (
        "Q of 50 Ω, Δf 5 µm?")
    assert not is_english("Какой Q?") and not is_english("Verstärker")


def test_translation_is_asked_once(tmp_path):
    asked = []
    ask = lambda q: asked.append(q) or "hairpin filter"
    cache = tmp_path / "t.json"
    assert Translator(cache, ask)("шпилечный  фильтр") == "hairpin filter"  # the original is not searched for
    assert Translator(cache, ask)("шпилечный фильтр") == "hairpin filter" and len(asked) == 1


def test_failure_falls_back_to_the_original(tmp_path, capsys):
    def broken(q):
        raise RuntimeError("refusal")

    cache = tmp_path / "t.json"
    assert Translator(cache, broken)("фильтр") == "фильтр"
    assert "without translation" in capsys.readouterr().err and not cache.exists()


def test_second_version_helps_word_search(tmp_path):
    art = tmp_path / "articles"
    pdf(art / "public/a.pdf", "Hairpin resonators occupy little substrate area.")
    pdf(art / "public/b.pdf", "Combline cavities are tuned by metal screws.")
    s = ArticleStore(tmp_path / "db", Embedder())
    s.sync(art)
    assert s.search(["шпилечные резонаторы", "hairpin resonators"])[0].chunk.doc == "public/a.pdf"
    assert s.search(["гребенчатые", "combline cavities"])[0].chunk.doc == "public/b.pdf"
