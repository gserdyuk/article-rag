import hashlib

import pymupdf
import pytest

from article_rag.store import ArticleStore, _tokens


class Embedder:
    """Offline bag-of-words hashing; counts texts to prove that sync is incremental."""

    def __init__(self):
        self.count = 0

    def __call__(self, texts):
        self.count += len(texts)
        out = []
        for t in texts:
            v = [1e-3] * 256
            for w in _tokens(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
            out.append(v)
        return out


def pdf(path, *pages):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = pymupdf.open()
    for text in pages:
        p = d.new_page()
        if text:
            p.insert_text((72, 72), text)
    d.save(path)
    d.close()


@pytest.fixture
def setup(tmp_path):
    art = tmp_path / "articles"
    pdf(art / "public/hairpin.pdf", "Introduction to microstrip.", "Hairpin filter with FBW 5% and Q of 120.")
    pdf(art / "public/combline.pdf", "Combline cavity filter tuned by screws.")
    pdf(art / "internal/secret.pdf", "Internal hairpin prototype measurements.")
    e = Embedder()
    s = ArticleStore(tmp_path / "db", e)
    return art, s, e, s.sync(art)


def test_first_sync_and_citation(setup):
    _, s, _, report = setup
    assert len(report.added) == 3
    hit = s.search("hairpin FBW 5%")[0].chunk
    assert (hit.doc, hit.page) == ("public/hairpin.pdf", 2)


def test_internal_is_hidden_by_default(setup):
    _, s, _, _ = setup
    q = "internal hairpin prototype measurements"
    assert all(h.chunk.access == "public" for h in s.search(q, k=50))
    assert s.search(q, allowed=("public", "internal"))[0].chunk.doc == "internal/secret.pdf"
    assert s.search(q, allowed=()) == []
    with pytest.raises(ValueError):
        s.search(q, allowed=("admin",))


def test_sync_touches_only_changes(setup):
    art, s, e, _ = setup
    e.count = 0
    assert len(s.sync(art).unchanged) == 3 and e.count == 0
    pdf(art / "public/combline.pdf", "Interdigital filter replaces the old text.")
    (art / "public/hairpin.pdf").unlink()
    r = s.sync(art)
    assert (r.updated, r.removed, e.count) == (["public/combline.pdf"], ["public/hairpin.pdf"], 1)
    texts = " ".join(h.chunk.text for h in s.search("filter", k=50))
    assert "Interdigital" in texts and "Combline" not in texts and "Hairpin" not in texts


def test_moving_to_internal_revokes_access(setup):
    art, s, e, _ = setup
    s.sync(art)
    e.count = 0
    (art / "public/hairpin.pdf").rename(art / "internal/hairpin.pdf")
    r = s.sync(art)
    assert (r.added, r.removed, e.count) == (["internal/hairpin.pdf"], ["public/hairpin.pdf"], 0)
    assert all("hairpin" not in h.chunk.doc for h in s.search("hairpin FBW", k=50))


def test_scan_without_text_is_reported(setup):
    art, s, _, _ = setup
    pdf(art / "public/scan.pdf", "")
    assert s.sync(art).empty == ["public/scan.pdf"]


def test_section_and_article_around_a_hit(tmp_path):
    art = tmp_path / "articles"
    pdf(art / "public/a.pdf", "I. INTRODUCTION\nThis article describes several microwave filters.",
        "II. DESIGN\nThe coupling matrix gives the dimensions of the resonators.\nA. Layout\n"
        "Hairpin resonators occupy the substrate of the filter.",
        "III. MEASUREMENTS\nThe measured insertion loss agrees with simulation.\nREFERENCES\n[1] Hairpin hairpin hairpin book.")
    (art / "catalog.yaml").write_text(
        "file:public/a.pdf: {title: On filters, authors: [Ann Lee, Bob Ray], year: 2020, pdf_url: 'https://x.test/a.pdf'}")
    s = ArticleStore(tmp_path / "db", Embedder())
    s.sync(art)
    c = s.search("hairpin resonators substrate")[0].chunk
    assert c.cite == "Lee et al., 2020, II. DESIGN > A. Layout, p. 2"
    assert c.link == "https://x.test/a.pdf#page=2"
    design = next(x for x in s.outline("public/a.pdf") if x["number"] == "II")
    text = s.read_section(design["id"])
    assert "coupling matrix" in text and "occupy the substrate" in text and "insertion loss" not in text
    whole = s.read_source("public/a.pdf")
    assert "several microwave" in whole and "insertion loss" in whole and "book" not in whole
    assert all("book" not in h.chunk.text for h in s.search("hairpin book", k=50))


def test_reading_up_respects_access(setup):
    _, s, _, _ = setup
    hidden = s.search("prototype", allowed=("internal",))[0].chunk
    for read, key in ((s.read_section, hidden.section_id), (s.read_source, hidden.doc), (s.outline, hidden.doc)):
        with pytest.raises(KeyError):
            read(key)
        assert read(key, ("internal",))


def test_only_the_newest_version_is_indexed(tmp_path):
    art = tmp_path / "articles"
    pdf(art / "public/2001.00001v1_x.pdf", "Old text about combline filters here.")
    pdf(art / "public/2001.00001v2_x.pdf", "New text about combline filters here.")
    s = ArticleStore(tmp_path / "db", Embedder())
    r = s.sync(art)
    assert (r.added, r.other_versions) == (["public/2001.00001v2_x.pdf"], ["public/2001.00001v1_x.pdf"])
    c = s.search("combline")[0].chunk
    assert c.text.startswith("New") and c.link == "https://arxiv.org/pdf/2001.00001v2#page=1"


def test_one_source_cannot_take_all_places(tmp_path):
    art = tmp_path / "articles"
    pdf(art / "public/book.pdf", *[f"Hairpin filter hairpin filter about {w}." for w in
        ("coupling", "losses", "tuning", "layout", "copper", "ceramics")])
    pdf(art / "public/b.pdf", "A short note that mentions one hairpin filter among other things.")
    s = ArticleStore(tmp_path / "db", Embedder())
    s.sync(art)
    docs = [h.chunk.doc for h in s.search("hairpin filter")]
    assert docs.count("public/book.pdf") == 2 and "public/b.pdf" in docs


def test_catalog_edit_changes_citation_without_new_vectors(setup):
    art, s, e, _ = setup
    e.count = 0
    (art / "catalog.yaml").write_text("file:public/combline.pdf: {title: combline, year: 1999}")
    assert s.sync(art).updated == ["public/combline.pdf"] and e.count == 0
    assert s.search("combline cavity")[0].chunk.year == 1999


def words(store, query, allowed=("public",), types=None):
    return [i.split("#")[0] for i in store._by_words(query, list(allowed), types, 50)]


def test_word_search_forms_ligatures_and_operators(tmp_path):
    art = tmp_path / "articles"
    pdf(art / "public/a.pdf", "Several eighth-order filters with measured losses.")
    s = ArticleStore(tmp_path / "db", Embedder())
    s.sync(art)
    assert words(s, "\ufb01lter loss") == ["public/a.pdf"]  # ligature in the query, other word forms in the text
    assert words(s, "eighth-order") == ["public/a.pdf"] and words(s, "order-eighth") == []
    for odd in ('"', "NOT AND OR (", "x* NEAR(", "???", ""):
        assert words(s, odd) == []


def test_order_of_a_filter_is_found_in_both_spellings(tmp_path):
    pdf(tmp_path / "a/public/digits.pdf", "Element values for the 8TH-ORDER bandpass network.")
    pdf(tmp_path / "a/public/letters.pdf", "An eighth-order bandpass network was built.")
    pdf(tmp_path / "a/public/other.pdf", "A third-order bandpass network and 18 resonators.")
    s = ArticleStore(tmp_path / "db", Embedder())
    s.sync(tmp_path / "a")
    for query in ("eighth-order", "8th order", "Eighth"):
        assert {i.split("#")[0] for i in words(s, query) if "other" not in i} == {
            "public/digits.pdf", "public/letters.pdf"}, query
    assert not any("other" in i for i in words(s, "eighth-order"))


def test_word_index_follows_changes_and_access(setup):
    art, s, _, _ = setup
    assert words(s, "prototype") == [] and words(s, "prototype", ("internal",)) == ["internal/secret.pdf"]
    assert words(s, "combline", types=["book"]) == []
    pdf(art / "public/combline.pdf", "Interdigital filter replaces the old text.")
    s.sync(art)
    assert words(s, "combline screws") == ["public/combline.pdf"]  # the title still says combline
    assert words(s, "screws") == [] and words(s, "interdigital") == ["public/combline.pdf"]


def test_old_library_gets_a_word_index_without_new_vectors(setup, tmp_path):
    _, s, e, _ = setup
    with s.db:
        s.db.execute("DROP TABLE chunk_fts")
    e.count = 0
    again = ArticleStore(tmp_path / "db", e)
    assert words(again, "hairpin FBW 5%")[0] == "public/hairpin.pdf" and e.count == 0


def test_crash_while_moving_files_keeps_the_other_vectors(tmp_path):
    art = tmp_path / "articles"
    for n in ("a", "b", "c"):
        pdf(art / f"public/{n}.pdf", f"Filter {n * 5} has resonators and coupling gaps.")
    e = Embedder()
    s = ArticleStore(tmp_path / "db", e)
    s.sync(art)
    (art / "public/books").mkdir()
    for n in ("a", "b", "c"):
        (art / f"public/{n}.pdf").rename(art / f"public/books/{n}.pdf")
    pdf(art / "public/0new.pdf", "A new article about cavity filters.")
    real, calls = s._index, []

    def crash(doc, *a):
        calls.append(doc)
        if len(calls) == 2:
            raise RuntimeError("power off")
        return real(doc, *a)

    s._index = crash
    with pytest.raises(RuntimeError):
        s.sync(art)
    s._index, e.count = real, 0
    s.sync(art)
    assert e.count == 2  # the new article and the one file that was being moved
    assert {h.chunk.doc for h in s.search("filter", k=50)} == {
        "public/0new.pdf", "public/books/a.pdf", "public/books/b.pdf", "public/books/c.pdf"}
