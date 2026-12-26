"""What the reader gets: the lowest section around a hit. A long section is cut between paragraphs,
a tiny one is replaced by its parent."""
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from .store import ArticleStore, Chunk

LONG = 8000  # characters, about 2000 tokens
TINY = 600  # about 150 tokens
SKIPPED = ("fragment", "contents")  # axis labels and the like; read_section still shows them


@dataclass
class Passage:
    chunk: Chunk  # the best hit: exact page and text for the citation
    section_id: int  # pass to read_section for the whole section
    section: str
    part: int
    parts: int
    page: int
    page_to: int
    text: str
    parent_id: int | None
    previous_id: int | None
    next_id: int | None
    covers: range = range(0)  # positions in the file of the sections the text is taken from
    hits: list[Chunk] = field(default_factory=list)


def split_parts(elements: Sequence, limit: int = LONG) -> list[list]:
    """Parts of similar size. A part starts with a paragraph, so a table, a caption or a formula
    stays with the text before it."""
    left = sum(len(e["text"]) for e in elements)
    count = math.ceil(left / limit)
    parts, size = [[]], 0
    for e in elements:
        remaining = count - len(parts) + 1
        lead_in = parts[-1] and parts[-1][-1]["text"].rstrip().endswith(":")
        if remaining > 1 and parts[-1] and e["type"] == "paragraph" and not lead_in and (
                size + len(e["text"]) / 2 > left / remaining):
            parts.append([])
            left, size = left - size, 0
        parts[-1].append(e)
        size += len(e["text"])
    return parts


def find(store: ArticleStore, query: str | Sequence[str], allowed: Sequence[str] = ("public",), k: int = 5,
         types: Sequence[str] | None = None, per_source: int | None = 2) -> list[Passage]:
    """Like store.search, but returns k different passages. Hits in one passage are joined."""
    db, out, spans, taken = store.db, [], [], {}
    outlines: dict[str, list] = {}
    for hit in store.search(query, allowed, k * 6, types, per_source=None):
        c = hit.chunk
        if c.doc not in outlines:
            outlines[c.doc] = db.execute("SELECT * FROM section WHERE doc = ? ORDER BY ord", (c.doc,)).fetchall()
        sections = outlines[c.doc]
        by_id = {s["id"]: s for s in sections}

        def elements(first: int, last: int) -> list[dict]:
            rows = []
            for s in sections[first:last]:
                if s["ord"] > first and s["level"]:
                    heading = f"{s['number']}. {s['title']}" if s["number"] else s["title"]
                    rows.append({"id": None, "ord": -1, "type": "paragraph", "text": heading + ":",
                                 "page": s["page"], "page_to": s["page"], "section_id": s["id"]})
                rows += [dict(e) for e in db.execute(
                    "SELECT * FROM element WHERE section_id = ? ORDER BY ord", (s["id"],)) if e["type"] not in SKIPPED]
            return rows

        def subtree_end(s) -> int:
            return next((t["ord"] for t in sections[s["ord"] + 1:] if t["level"] <= s["level"]), len(sections))

        section = by_id[c.section_id]
        first, last = section["ord"], section["ord"] + 1
        body = elements(first, last)
        while sum(len(e["text"]) for e in body) < TINY and section["level"]:
            # first take the subsections, then climb to the parent
            wider = section if last < subtree_end(section) else by_id.get(section["parent_id"])
            if wider is None:
                break
            bigger = elements(wider["ord"], subtree_end(wider))
            if sum(len(e["text"]) for e in bigger) > LONG:
                break
            section, first, last, body = wider, wider["ord"], subtree_end(wider), bigger

        first_element = db.execute("SELECT first_element FROM chunk WHERE id = ?", (c.id,)).fetchone()[0]
        parts = split_parts(body)
        part = next(n for n, p in enumerate(parts, start=1)
                    if any(e["section_id"] == c.section_id and e["ord"] == first_element for e in p))

        same = next((n for n, (doc, a, b, p, _) in enumerate(spans)
                     if doc == c.doc and a < last and first < b and (p == part or (a, b) != (first, last))), None)
        if same is not None and (spans[same][2] - spans[same][1]) >= last - first:
            out[same].hits.append(c)
            continue
        if same is None and (len(out) == k or per_source and taken.get(c.doc, 0) >= per_source):
            continue
        text, page = [], None
        for e in parts[part - 1]:
            if e["page"] != page:
                page = e["page"]
                text.append(f"[page {page}]")
            text.append(e["text"])
        path = c.section if section["id"] == c.section_id else store.section_path(section["id"])
        found = Passage(
            chunk=c, section_id=section["id"], section=path, part=part, parts=len(parts),
            page=parts[part - 1][0]["page"], page_to=max(e["page_to"] for e in parts[part - 1]),
            text="\n\n".join(text), parent_id=section["parent_id"],
            previous_id=sections[first - 1]["id"] if first else None,
            next_id=sections[last]["id"] if last < len(sections) else None,
            covers=range(first, last), hits=[c])
        if same is not None:  # a wider passage covers one that is already in the list
            found.chunk, found.hits = out[same].chunk, out[same].hits + [c]
            out[same], spans[same] = found, (c.doc, first, last, part, len(parts))
            continue
        out.append(found)
        spans.append((c.doc, first, last, part, len(parts)))
        taken[c.doc] = taken.get(c.doc, 0) + 1
    return out
