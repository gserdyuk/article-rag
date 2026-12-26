"""Library: SQLite keeps the structure, Chroma keeps the vectors. Both are rebuilt from the PDFs.

source (article, book, thesis) -> file -> section (tree) -> element -> chunk
"""
import json
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chromadb

from . import catalog as cat
from . import figures as figs
from .ingest import file_hash, make_chunks
from .parse import PARSER_VERSION, parse

ACCESS_LEVELS = ("public", "internal")
Embed = Callable[[list[str]], list[list[float]]]

SCHEMA = """
CREATE TABLE IF NOT EXISTS source(id TEXT PRIMARY KEY, type TEXT, title TEXT, authors TEXT, year INT,
  venue TEXT, volume TEXT, pages TEXT, doi TEXT, isbn TEXT, license TEXT, url TEXT, pdf_url TEXT);
CREATE TABLE IF NOT EXISTS file(doc TEXT PRIMARY KEY, source_id TEXT REFERENCES source(id), version INT,
  hash TEXT, access TEXT NOT NULL, fingerprint TEXT);
CREATE TABLE IF NOT EXISTS section(id INTEGER PRIMARY KEY, doc TEXT REFERENCES file(doc) ON DELETE CASCADE,
  parent_id INT REFERENCES section(id) ON DELETE CASCADE, ord INT, level INT, number TEXT, title TEXT,
  kind TEXT, page INT, page_to INT);
CREATE TABLE IF NOT EXISTS element(id INTEGER PRIMARY KEY, section_id INT REFERENCES section(id) ON DELETE CASCADE,
  ord INT, type TEXT, label TEXT, page INT, page_to INT, bbox TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS chunk(id TEXT PRIMARY KEY, doc TEXT REFERENCES file(doc) ON DELETE CASCADE,
  section_id INT REFERENCES section(id) ON DELETE CASCADE, ord INT, first_element INT, last_element INT,
  page INT, page_to INT, text TEXT);
-- Reserved: which source cites which. Not filled yet.
CREATE TABLE IF NOT EXISTS citation(from_source TEXT, to_source TEXT, raw TEXT);
-- Words of every chunk with its title and headings. rowid = chunk.rowid; the text itself is not stored twice.
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(body, content='', contentless_delete=1,
  tokenize='porter unicode61');
CREATE INDEX IF NOT EXISTS section_doc ON section(doc, ord);
CREATE INDEX IF NOT EXISTS element_section ON element(section_id, ord);
CREATE INDEX IF NOT EXISTS chunk_doc ON chunk(doc, ord);
"""


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)  # no text layer: probably a scan
    other_versions: list[str] = field(default_factory=list)  # another file of the same source is indexed


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    doc: str
    page: int
    page_to: int
    access: str
    section_id: int
    section: str  # "II. Design > A. Layout"
    title: str
    authors: tuple[str, ...]
    year: int | None
    type: str
    pdf_url: str | None

    @property
    def cite(self) -> str:
        who = self.authors[0].split()[-1] + (" et al." if len(self.authors) > 1 else "") if self.authors else self.title
        pages = f"p. {self.page}" if self.page == self.page_to else f"pp. {self.page}-{self.page_to}"
        return ", ".join(str(x) for x in (who, self.year, self.section, pages) if x)

    @property
    def link(self) -> str | None:
        return f"{self.pdf_url}#page={self.page}" if self.pdf_url else None


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+(?:[.\-]\w+)*%?", text.lower())


ORDINALS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth").split()
SAME = {}  # "eighth" <-> "8th": the order of a filter is written both ways
for _n, _word in enumerate(ORDINALS, start=1):
    _short = f"{_n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(_n, 'th') }"
    SAME |= {_word: _short, _short: _word}


def _both_spellings(words: Sequence[str]) -> list[str]:
    """Every word, and after it the other spelling of an ordinal number in it: "eighth-order", "8th-order"."""
    out = []
    for word in words:
        parts = re.split(r"([.\-])", word)
        out += [word, "".join(SAME.get(p, p) for p in parts)]
    return list(dict.fromkeys(out))


def _marks(values: Sequence) -> str:
    return ",".join("?" * len(values))


def _context(title: str, path: str, text: str) -> str:
    """What both searches see: the text together with where it comes from."""
    return f"{title} > {path}\n{text}"


def _heading(number: str | None, title: str) -> str:
    return f"{number}. {title}" if number else title


class ArticleStore:
    """`embed` is injected, so the embedding model can be changed without touching the store.
    Vectors of different models are not comparable: use a separate `path` for each model."""

    def __init__(self, path: Path, embed: Embed):
        self._embed = embed
        Path(path).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(Path(path) / "library.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self._fill_words()
        client = chromadb.PersistentClient(str(Path(path) / "chroma"))
        self._col = client.get_or_create_collection(
            "chunks", embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    # ---------------------------------------------------------------- indexing

    def _fill_words(self) -> None:
        """Build the word index for a library made before it existed. Vectors are not touched."""
        count = lambda table: self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        if count("chunk") == count("chunk_fts"):
            return
        rows = self.db.execute("SELECT c.rowid AS n, c.section_id, c.text, s.title FROM chunk c "
                               "JOIN file f ON f.doc = c.doc JOIN source s ON s.id = f.source_id").fetchall()
        paths = {i: self.section_path(i) for i in {r["section_id"] for r in rows}}
        with self.db:
            self.db.execute("INSERT INTO chunk_fts(chunk_fts) VALUES('delete-all')")
            self._add_words((r["n"], _context(r["title"], paths[r["section_id"]], r["text"])) for r in rows)

    def _add_words(self, rows) -> None:
        # NFKC: PDF text has ligatures, and "\ufb01lter" must match "filter"
        self.db.executemany("INSERT INTO chunk_fts(rowid, body) VALUES(?, ?)",
                            ((n, unicodedata.normalize("NFKC", text)) for n, text in rows))

    def sync(self, articles: Path, figures: Path | None = None) -> SyncReport:
        """Bring the library in line with articles/<access>/**.pdf, touching only changed files.
        `figures`: folder with what figures.py has read; new readings count as a change of their file."""
        report, catalog = SyncReport(), cat.load(articles)
        files: dict[str, list[tuple]] = {}
        for level, access in enumerate(ACCESS_LEVELS):
            for path in sorted((articles / access).rglob("*.pdf")):
                doc = path.relative_to(articles).as_posix()
                digest = file_hash(path)
                source, version = cat.describe(doc, digest, catalog)
                files.setdefault(source.id, []).append((level, -(version or 0), doc, path, digest, source, access))

        rows = self.db.execute("SELECT doc, fingerprint, hash FROM file").fetchall()
        known = {r["doc"]: r["fingerprint"] for r in rows}
        hashes = {r["doc"]: r["hash"] for r in rows}
        keep = set()
        for copies in files.values():
            copies.sort(key=lambda c: c[:3])  # public first, then the newest version
            report.other_versions += [c[2] for c in copies[1:]]
            keep.add(copies[0][2])
        present = {copies[0][4] for copies in files.values()}
        moved: dict[str, str] = {}  # hash -> old place
        for doc in known.keys() - keep:  # before adding: a moved file must not stay readable at the old place
            report.removed.append(doc)
            if hashes[doc] in present and hashes[doc] not in moved:
                moved[hashes[doc]] = doc  # the same file in another folder: its vectors are still good
            else:
                self._drop(doc)

        # Moved files go first, one at a time: a crash can cost the vectors of one file, not of all.
        for copies in sorted(files.values(), key=lambda c: c[0][4] not in moved):
            _, version, doc, path, digest, source, access = copies[0]
            fingerprint = json.dumps([PARSER_VERSION, digest, access, asdict(source)], ensure_ascii=False)
            seen = figs.file(figures, digest) if figures else None
            if seen and seen.exists():
                fingerprint += file_hash(seen)
            else:
                seen = None
            if known.get(doc) == fingerprint:
                report.unchanged.append(doc)
                continue
            vectors = {}
            if digest in moved:
                vectors = self._vectors(moved[digest])
                self._drop(moved.pop(digest))
            if not self._index(doc, path, digest, source, -version or None, access, fingerprint, vectors, seen):
                report.empty.append(doc)
            else:
                (report.updated if doc in known else report.added).append(doc)
        with self.db:
            self.db.execute("DELETE FROM source WHERE id NOT IN (SELECT source_id FROM file)")
        return report

    def _drop(self, doc: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM chunk_fts WHERE rowid IN (SELECT rowid FROM chunk WHERE doc = ?)", (doc,))
            self.db.execute("DELETE FROM file WHERE doc = ?", (doc,))
        self._col.delete(where={"doc": doc})

    def _vectors(self, doc: str) -> dict:
        old = self._col.get(where={"doc": doc}, include=["documents", "embeddings"])
        return dict(zip(old["documents"], old["embeddings"])) if old["ids"] else {}

    def _index(self, doc, path, digest, source, version, access, fingerprint, vectors=None, seen=None) -> bool:
        sections = parse(path)
        if seen:
            figs.add(sections, json.loads(seen.read_text(encoding="utf-8")))
        drafts = make_chunks(sections)
        paths, stack = [], []
        for s in sections:
            del stack[max(s.level - 1, 0):]
            stack.append(_heading(s.number, s.title))
            paths.append(" > ".join(stack))
        # The vector and the word index see where the text comes from; the reader gets the clean text.
        texts = [_context(source.title, paths[d.section], d.text) for d in drafts]
        vectors = (vectors or {}) | self._vectors(doc)
        todo = [t for t in dict.fromkeys(texts) if t not in vectors]
        if todo:
            vectors |= dict(zip(todo, self._embed(todo)))

        # The SQLite row is written last, in one transaction: after a crash the file is indexed again.
        self._drop(doc)
        ids = [f"{doc}#{n}" for n in range(len(drafts))]
        if ids:
            self._col.add(ids=ids, documents=texts, embeddings=[[float(x) for x in vectors[t]] for t in texts],  # kept: arrays, new: lists
                          metadatas=[{"doc": doc, "access": access} for _ in ids])
        with self.db:
            row = asdict(source) | {"authors": json.dumps(source.authors, ensure_ascii=False)}
            self.db.execute(
                f"INSERT INTO source({','.join(row)}) VALUES({','.join(':' + k for k in row)}) "
                f"ON CONFLICT(id) DO UPDATE SET {','.join(f'{k}=excluded.{k}' for k in row if k != 'id')}", row)
            self.db.execute("INSERT INTO file VALUES(?,?,?,?,?,?)",
                             (doc, source.id, version, digest, access, fingerprint))
            section_ids, parents = [], []
            for n, s in enumerate(sections):
                while parents and parents[-1][0] >= s.level:
                    parents.pop()
                page_to = max([s.page] + [e.page_to for e in s.elements])
                section_ids.append(self.db.execute(
                    "INSERT INTO section(doc,parent_id,ord,level,number,title,kind,page,page_to) VALUES(?,?,?,?,?,?,?,?,?)",
                    (doc, parents[-1][1] if parents else None, n, s.level, s.number, s.title, s.kind, s.page, page_to),
                ).lastrowid)
                if s.level:
                    parents.append((s.level, section_ids[-1]))
                self.db.executemany(
                    "INSERT INTO element(section_id,ord,type,label,page,page_to,bbox,text) VALUES(?,?,?,?,?,?,?,?)",
                    [(section_ids[-1], i, e.type, e.label, e.page, e.page_to, json.dumps(e.bbox), e.text)
                     for i, e in enumerate(s.elements)])
            self.db.executemany(
                "INSERT INTO chunk VALUES(?,?,?,?,?,?,?,?,?)",
                [(i, doc, section_ids[d.section], n, d.first, d.last, d.page, d.page_to, d.text)
                 for n, (i, d) in enumerate(zip(ids, drafts))])
            rowids = [r[0] for r in self.db.execute("SELECT rowid FROM chunk WHERE doc = ? ORDER BY ord", (doc,))]
            self._add_words(zip(rowids, texts))
        return bool(drafts)

    # ---------------------------------------------------------------- reading

    def _allowed(self, allowed: Sequence[str]) -> list[str]:
        unknown = set(allowed) - set(ACCESS_LEVELS)
        if unknown:
            raise ValueError(f"unknown access levels: {sorted(unknown)}")
        return list(allowed)

    def chunks(self, ids: Sequence[str], allowed: Sequence[str] = ("public",)) -> dict[str, Chunk]:
        return self._load(list(ids), self._allowed(allowed))

    def _load(self, ids: Sequence[str], allowed: list[str]) -> dict[str, Chunk]:
        rows = self.db.execute(
            "SELECT c.*, f.access, s.title, s.authors, s.year, s.type, s.pdf_url FROM chunk c "
            "JOIN file f ON f.doc = c.doc JOIN source s ON s.id = f.source_id "
            f"WHERE c.id IN ({_marks(ids)}) AND f.access IN ({_marks(allowed)})", [*ids, *allowed]).fetchall()
        paths = {i: self.section_path(i) for i in {r["section_id"] for r in rows}}
        return {r["id"]: Chunk(r["id"], r["text"], r["doc"], r["page"], r["page_to"], r["access"], r["section_id"],
                               paths[r["section_id"]], r["title"], tuple(json.loads(r["authors"])), r["year"],
                               r["type"], r["pdf_url"]) for r in rows}

    def _by_words(self, query: str, allowed: list[str], types: Sequence[str] | None, limit: int) -> list[str]:
        words = _both_spellings(_tokens(unicodedata.normalize("NFKC", query)))
        if not words:
            return []
        sql = ("SELECT c.id FROM chunk_fts JOIN chunk c ON c.rowid = chunk_fts.rowid JOIN file f ON f.doc = c.doc "
               "JOIN source s ON s.id = f.source_id WHERE chunk_fts MATCH ? "
               f"AND f.access IN ({_marks(allowed)})")
        # Quotes make every word a literal: "8th-order" is the phrase "8th order", OR is not an operator.
        args = [" OR ".join(f'"{w}"' for w in words), *allowed]
        if types:
            sql += f" AND s.type IN ({_marks(types)})"
            args += types
        return [r["id"] for r in self.db.execute(sql + " ORDER BY bm25(chunk_fts) LIMIT ?", [*args, limit])]

    def section_path(self, section_id: int) -> str:
        parts, i = [], section_id
        while i:
            r = self.db.execute("SELECT parent_id, number, title FROM section WHERE id = ?", (i,)).fetchone()
            parts.append(_heading(r["number"], r["title"]))
            i = r["parent_id"]
        return " > ".join(reversed(parts))

    def search(self, query: str | Sequence[str], allowed: Sequence[str] = ("public",), k: int = 5,
               types: Sequence[str] | None = None, per_source: int | None = 2) -> list[Hit]:
        """Vector + words (BM25 in FTS5), merged by reciprocal rank. `query` may be several versions of one question,
        for example in two languages. Access is filtered BEFORE both searches.
        `per_source` stops one long book from taking all the places."""
        allowed = self._allowed(allowed)
        total = self._col.count()
        if not allowed or not total:
            return []
        versions = [query] if isinstance(query, str) else list(query)
        pool = min(max(10 * k, 50), total)
        where: dict = {"access": {"$in": allowed}}
        if types:
            docs = [r["doc"] for r in self.db.execute(
                f"SELECT doc FROM file JOIN source s ON s.id = source_id WHERE s.type IN ({_marks(types)})", list(types))]
            if not docs:
                return []
            where = {"$and": [where, {"doc": {"$in": docs}}]}
        rankings = self._col.query(query_embeddings=self._embed(versions), n_results=pool, where=where,
                                   include=[])["ids"]
        rankings += [self._by_words(v, allowed, types, pool) for v in versions]
        chunks = self._load(list({i for ranking in rankings for i in ranking}), allowed)

        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                if i in chunks:  # SQLite decides what may be shown, even if Chroma is out of date
                    fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
        hits, taken = [], {}
        for i in sorted(fused, key=lambda i: -fused[i]):
            doc = chunks[i].doc
            if per_source and taken.get(doc, 0) >= per_source:
                continue
            taken[doc] = taken.get(doc, 0) + 1
            hits.append(Hit(chunks[i], fused[i]))
            if len(hits) == k:
                break
        return hits

    def outline(self, doc: str, allowed: Sequence[str] = ("public",)) -> list[dict]:
        """Table of contents: section id, level, number, title, kind, pages."""
        self._check(doc, allowed)
        return [dict(r) for r in self.db.execute(
            "SELECT id, level, number, title, kind, page, page_to FROM section WHERE doc = ? ORDER BY ord", (doc,))]

    def read_section(self, section_id: int, allowed: Sequence[str] = ("public",)) -> str:
        """Full text of a section with its subsections."""
        row = self.db.execute("SELECT doc, ord, level FROM section WHERE id = ?", (section_id,)).fetchone()
        if not row:
            raise KeyError(section_id)
        self._check(row["doc"], allowed)
        end = self.db.execute("SELECT min(ord) FROM section WHERE doc = ? AND ord > ? AND level <= ?",
                               (row["doc"], row["ord"], row["level"])).fetchone()[0]
        return self._text(row["doc"], row["ord"], end)

    def read_source(self, doc: str, allowed: Sequence[str] = ("public",)) -> str:
        """Full text of an article or a book, without the list of references."""
        self._check(doc, allowed)
        return self._text(doc, 0, None)

    def _check(self, doc: str, allowed: Sequence[str]) -> None:
        row = self.db.execute("SELECT access FROM file WHERE doc = ?", (doc,)).fetchone()
        if not row or row["access"] not in self._allowed(allowed):
            raise KeyError(doc)  # the same answer for "hidden" and "absent": do not reveal hidden files

    def _text(self, doc: str, start: int, end: int | None) -> str:
        out, page = [], None
        for s in self.db.execute(
                "SELECT * FROM section WHERE doc = ? AND ord >= ? AND (? IS NULL OR ord < ?) ORDER BY ord",
                (doc, start, end, end)).fetchall():
            if s["kind"] == "references" and s["ord"] != start:
                continue
            if s["level"]:
                out.append(f"{'#' * s['level']} {_heading(s['number'], s['title'])}")
            for e in self.db.execute("SELECT * FROM element WHERE section_id = ? ORDER BY ord", (s["id"],)):
                if e["page"] != page:
                    page = e["page"]
                    out.append(f"[page {page}]")
                out.append(e["text"])
        return "\n\n".join(out)
