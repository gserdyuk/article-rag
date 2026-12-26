"""Evaluation questions: eval/questions.yaml. The right sections are found by a key phrase or by number,
in the parsed PDF, so the set does not depend on the index or on section ids."""
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .extract import _squash
from .parse import Section, parse


@dataclass
class Target:
    doc: str
    ord: int  # position of the section in the file
    title: str
    page: int


@dataclass
class Question:
    id: str
    q: str
    where: list[dict]
    answer: str = ""
    absent: list[str] = field(default_factory=list)
    status: str = "draft"  # draft | checked
    targets: list[Target] = field(default_factory=list)


@lru_cache(maxsize=None)
def _parsed(path: Path) -> list[Section]:
    return parse(path)


def _full_numbers(sections: list[Section]) -> list[str]:
    """'A' under 'II' becomes 'II.A'; '2.9.4' stays."""
    out, top = [], ""
    for s in sections:
        if s.level == 1:
            top = s.number or ""
        out.append(f"{top}.{s.number}" if s.number and re.fullmatch("[A-Z]", s.number) and s.level > 1 else s.number or "")
    return out


def _find_file(articles: Path, source: str) -> Path:
    files = [p for p in articles.rglob("*.pdf") if p.name.startswith(source)]
    if len(files) != 1:
        raise ValueError(f"{source}: {len(files)} files")
    return files[0]


def _targets(articles: Path, where: dict) -> list[Target]:
    path = _find_file(articles, where["source"])
    sections = _parsed(path)
    numbers = _full_numbers(sections)
    out = []
    for n, s in enumerate(sections):
        if s.kind in ("references", "index"):
            continue
        if "section" in where:
            hit = numbers[n] == where["section"] or numbers[n].startswith(where["section"] + ".")
        else:
            key = re.escape(_squash(where["key"]))
            hit = re.search(rf"(?<!\d){key}", _squash(" ".join(e.text for e in s.elements)))
        if hit:
            out.append(Target(path.relative_to(articles).as_posix(), n, f"{numbers[n]} {s.title}".strip(), s.page))
    if not out:
        raise ValueError(f"nothing found for {where}")
    return out


def load(path: Path, articles: Path) -> list[Question]:
    questions = [Question(**item) for item in yaml.safe_load(path.read_text(encoding="utf-8"))]
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("duplicate question id")
    for q in questions:
        found = {(t.doc, t.ord): t for w in q.where for t in _targets(articles, w)}
        q.targets = list(found.values())
    return questions


def mentions(articles: Path, phrases: list[str]) -> list[str]:
    """Where the phrases of an unanswerable question do occur: a person must look at these places."""
    keys = [_squash(p) for p in phrases]
    return [f"{path.name}, p. {s.page}: {s.title}" for path in sorted(articles.rglob("*.pdf")) for s in _parsed(path)
            if s.kind not in ("references", "index") and (t := _squash(" ".join(e.text for e in s.elements)))
            and any(k in t for k in keys)]
