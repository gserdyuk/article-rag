"""Sections -> chunks for search. A chunk never leaves its section and knows its elements."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter

from .parse import Section

INDEXED = ("paragraph", "table", "caption", "figure")
NOT_INDEXED_SECTIONS = ("references", "acknowledgment", "exercises", "index")


@dataclass(frozen=True)
class Draft:
    section: int  # position in the list of sections
    first: int  # elements first..last of that section
    last: int
    page: int
    page_to: int
    text: str


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_chunks(sections: list[Section], size: int = 400, overlap: int = 60) -> list[Draft]:
    splitter = SentenceSplitter(chunk_size=size, chunk_overlap=overlap)
    room = size * 3  # characters; a rough limit for joining short paragraphs
    out: list[Draft] = []
    for s, section in enumerate(sections):
        if section.kind in NOT_INDEXED_SECTIONS:
            continue
        run: list[int] = []

        def flush() -> None:
            if not run:
                return
            part = [section.elements[i] for i in run]
            text = "\n\n".join(e.text for e in part)
            for piece in splitter.split_text(text):
                out.append(Draft(s, run[0], run[-1], part[0].page, max(e.page_to for e in part), piece))
            run.clear()

        length = 0
        for i, e in enumerate(section.elements):
            if e.type not in INDEXED:
                continue
            alone = e.type != "paragraph"  # a table or a caption is a chunk of its own
            if run and (alone or length + len(e.text) > room or section.elements[run[-1]].page_to != e.page):
                flush()
            if not run:
                length = 0
            run.append(i)
            length += len(e.text)
            if alone:
                flush()
        flush()
    return out
