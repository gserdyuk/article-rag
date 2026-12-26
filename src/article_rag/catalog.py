"""articles/catalog.yaml: bibliographic data by source id. Written once, then edited by hand:
rebuilding the index never touches it. Ids: arxiv:NNNN.NNNNN, or `file:<path>` entries for the rest."""
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RE_ARXIV = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v(\d+))?(?!\d)")
SOURCE_TYPES = ("article", "book", "thesis", "report")


@dataclass
class Source:
    id: str
    title: str
    type: str = "article"
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str | None = None  # journal, conference or publisher
    volume: str | None = None
    pages: str | None = None  # printed page numbers in the journal
    doi: str | None = None
    isbn: str | None = None
    license: str | None = None
    url: str | None = None
    pdf_url: str | None = None


def arxiv_id(name: str) -> tuple[str, int | None] | None:
    m = RE_ARXIV.search(name)
    return (m[1], int(m[2]) if m[2] else None) if m else None


def load(articles: Path) -> dict[str, dict]:
    path = articles / "catalog.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def describe(doc: str, digest: str, catalog: dict[str, dict]) -> tuple[Source, int | None]:
    """Source and version of a file. The id does not depend on the file name if there is a better one."""
    ax = arxiv_id(Path(doc).name)
    entry = dict(catalog.get(f"file:{doc}") or (catalog.get(f"arxiv:{ax[0]}") if ax else None) or {})
    ident = entry.pop("id", None) or (f"arxiv:{ax[0]}" if ax else None) or (
        f"doi:{entry['doi']}" if entry.get("doi") else f"sha256:{digest[:16]}")
    entry.setdefault("title", Path(doc).stem.replace("_", " "))
    if ax:
        version = f"v{ax[1]}" if ax[1] else ""
        entry.setdefault("url", f"https://arxiv.org/abs/{ax[0]}{version}")
        entry.setdefault("pdf_url", f"https://arxiv.org/pdf/{ax[0]}{version}")
    source = Source(id=ident, **entry)
    if source.type not in SOURCE_TYPES:
        raise ValueError(f"catalog.yaml, {ident}: unknown type {source.type!r}")
    return source, ax[1] if ax else None


def fetch_arxiv(ids: list[str]) -> dict[str, dict]:
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    url = f"https://export.arxiv.org/api/query?id_list={','.join(ids)}&max_results={len(ids)}"
    with urllib.request.urlopen(url, timeout=60) as reply:
        root = ET.fromstring(reply.read())
    out = {}
    for e in root.findall("a:entry", ns):
        ident = arxiv_id(e.findtext("a:id", "", ns))
        if not ident:
            continue
        out[f"arxiv:{ident[0]}"] = {k: v for k, v in {
            "title": " ".join(e.findtext("a:title", "", ns).split()),
            "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
            "year": int(e.findtext("a:published", "0000", ns)[:4]),
            "venue": " ".join(e.findtext("x:journal_ref", "", ns).split()) or None,
            "doi": e.findtext("x:doi", None, ns),
        }.items() if v}
    return out


def add_missing(articles: Path) -> list[str]:
    """Add arXiv entries that are not in the catalog yet. Existing entries stay as they are."""
    catalog = load(articles)
    found = {i[0] for p in articles.rglob("*.pdf") if (i := arxiv_id(p.name))}
    new = sorted(i for i in found if f"arxiv:{i}" not in catalog)
    if new:
        catalog |= fetch_arxiv(new)
        text = yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False, width=1000)
        (articles / "catalog.yaml").write_text(text, encoding="utf-8", newline="\n")
    return new
