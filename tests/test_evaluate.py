import pytest

from article_rag.evalset import Question, Target
from article_rag.evaluate import run, score, summary
from article_rag.store import ArticleStore
from test_store import Embedder, pdf


def test_score_counts_covered_sections_and_right_results():
    a, b, c = ("x", 1), ("x", 2), ("y", 1)
    s = score([{c}, {a, b}, {a}], {a, b}, 5)  # the second result covers both right sections
    assert (s.recall, s.precision, s.first) == (1, 2 / 5, 2)
    assert score([{c}, {a}], {a}, 1).first is None  # below k
    assert score([], {a}, 5).recall == 0
    assert summary([s, score([], {a}, 5)]) == {"hit": 0.5, "recall": 0.5, "precision": 0.2, "mrr": 0.25}


@pytest.fixture
def store(tmp_path):
    pdf(tmp_path / "articles/public/a.pdf", "Hairpin resonators occupy little substrate area.")
    pdf(tmp_path / "articles/public/b.pdf", "Combline cavities are tuned by metal screws.")
    s = ArticleStore(tmp_path / "db", Embedder())
    s.sync(tmp_path / "articles")
    return s


def question(store, q, **kw):
    r = store.db.execute("SELECT s.ord, s.title FROM section s JOIN chunk c ON c.section_id = s.id "
                         "WHERE s.doc = 'public/a.pdf'").fetchone()
    return Question("q", q, [{}], targets=[Target("public/a.pdf", r["ord"], r["title"], 1)], **kw)


def test_run_finds_the_right_section_and_skips_unanswerable(store):
    questions = [question(store, "hairpin resonators"), Question("none", "graphene", [])]
    results = run(store, questions, None, k=1)
    assert set(results) == {("original", "fragments"), ("original", "passages")}
    assert all(list(r) == ["q"] and r["q"].first == 1 for r in results.values())


def test_translation_is_compared_with_the_original(store):
    results = run(store, [question(store, "шпилечный")], lambda q: "hairpin resonators", k=1)
    assert {language for language, _ in results} == {"original", "translation"}
    assert results["translation", "passages"]["q"].first == 1


def test_failed_translation_and_stale_index_stop_the_run(store):
    with pytest.raises(RuntimeError):
        run(store, [question(store, "шпилечный")], lambda q: q)
    q = question(store, "hairpin")
    q.targets[0].ord = 99
    with pytest.raises(ValueError):
        run(store, [q], None)
