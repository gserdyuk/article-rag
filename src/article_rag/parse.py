"""PDF -> sections and elements (paragraphs, tables, captions, formulas, code)."""
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

PARSER_VERSION = 1
TEXT_ONLY = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES

ROMAN = {r: n for n, r in enumerate(
    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split(), start=1)}
RE_ROMAN = re.compile(r"^([IVX]+)\.\s+(\S.{2,120})$")
RE_ARABIC = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z]\S.{1,120})$")
RE_LETTER = re.compile(r"^([A-Z])\.\s+([A-Z].{2,120})$")
RE_NAMED = re.compile(
    r"^(abstract|introduction|references|bibliography|acknowledge?ments?|conclusions?|index|appendix(?: [A-Z])?)\s*[:.\u2014-]?$", re.I)
RE_CHAPTER = re.compile(r"^chapter\s+(\d{1,2}|[IVX]+)\b[\s.:\u2014-]*(.*)$", re.I)
RE_LEADERS = re.compile(r"(\.\s*){5,}")  # dots of a table of contents
RE_CAPTION = re.compile(r"^(fig(?:ure)?\.?|table)\s*([IVXL]+|\d+(?:[.\-]\d+)*)\b", re.I)
KINDS = (
    ("references", r"reference|bibliograph"),
    ("exercises", r"^exercises|^answers to"),
    ("index", r"^index$"),
    ("abstract", r"^abstract"),
    ("acknowledgment", r"acknowledg"),
    ("introduction", r"introduction"),
    ("conclusion", r"conclusion|summary"),
    ("measurement", r"measure|experiment|result|validation|demonstration"),
    ("design", r"design|synthesis|implementation|fabrication|layout"),
    ("theory", r"theor|analysis|principle|background|network|topolog|matrix"),
    ("appendix", r"appendix"),
)


@dataclass
class Element:
    type: str  # paragraph | table | caption | formula | code | contents | fragment; figure: added by figures.py
    text: str
    page: int
    page_to: int
    bbox: tuple[float, float, float, float]
    label: str | None = None


@dataclass
class Section:
    level: int  # 0 = front matter, 1 = top level, 2 = subsection ...
    number: str | None
    title: str
    page: int
    kind: str = "other"
    elements: list[Element] = field(default_factory=list)


@dataclass
class _Block:
    lines: list[str]
    page: int
    bbox: tuple[float, float, float, float]
    sizes: list[float]


def section_kind(title: str) -> str:
    return next((k for k, pattern in KINDS if re.search(pattern, title, re.I)), "other")


def _named(lines: list[str], j: int) -> str | None:
    """Unnumbered heading such as 'References'. The tail of a wrapped sentence does not count."""
    m = RE_NAMED.match(lines[j])
    wrapped = j > 0 and not re.search(r"[.:!?\])]$", lines[j - 1])
    return (m[1].title() if " " in m[1] else m[1].capitalize()) if m and m[1][0].isupper() and not wrapped else None


def _is_prose(lines: list[str], j: int) -> bool:
    """'A. Smith, now retired, was previously' looks like a heading; the next line gives it away."""
    return len(lines[j]) > 45 and j + 1 < len(lines) and lines[j + 1][:1].islower()


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _blocks(pdf: pymupdf.Document) -> list[_Block]:
    out = []
    for page_no, page in enumerate(pdf, start=1):
        for b in page.get_text("dict", flags=TEXT_ONLY)["blocks"]:
            rows: list[list] = []  # [y of the middle, height, size, [(x, text)]]
            for line in b.get("lines", []):
                if abs(line["dir"][0]) < 0.9:  # rotated: arXiv stamp, axis labels
                    continue
                text = "".join(s["text"] for s in line["spans"])
                if not text.strip():
                    continue
                x, top, _, bottom = line["bbox"]
                size = max(s["size"] for s in line["spans"] if s["text"].strip())
                middle, height = (top + bottom) / 2, bottom - top
                # "2.3" and "Filter Prototype", or the cells of a table row, are one visual line
                if rows and abs(rows[-1][0] - middle) < 0.3 * min(rows[-1][1], height) and x >= rows[-1][3][-1][0]:
                    rows[-1][3].append((x, text))
                    rows[-1][2] = max(rows[-1][2], size)
                else:
                    rows.append([middle, height, size, [(x, text)]])
            lines = [re.sub(r"\s+", " ", " ".join(t for _, t in row[3])).strip() for row in rows]
            if lines:
                out.append(_Block(lines, page_no, tuple(round(v, 1) for v in b["bbox"]), [round(row[2], 1) for row in rows]))
    return out


def _drop_running_heads(blocks: list[_Block], pdf: pymupdf.Document) -> list[_Block]:
    """Headers and footers: the same text, digits aside, near the edge of three or more pages."""
    def key(b):
        return re.sub(r"\d+", "#", " ".join(b.lines))

    def at_edge(b):
        height = pdf[b.page - 1].rect.height
        return b.bbox[3] < 0.12 * height or b.bbox[1] > 0.9 * height

    pages = Counter(k for k, _ in {(key(b), b.page) for b in blocks if at_edge(b) and not RE_CAPTION.match(b.lines[0])})
    return [b for b in blocks if not (at_edge(b) and (pages[key(b)] >= 3 or key(b) == "#"))]


def _headings_from_outline(pdf, blocks) -> dict[tuple[int, int], tuple[int, str | None, str]]:
    """PDF bookmarks, used only if most of them can be found in the text."""
    toc = [(lv, re.sub(r"\s+", " ", t).strip(), p) for lv, t, p in pdf.get_toc() if _norm(t) and p > 0]
    if len(toc) < 3:
        return {}
    found, after = {}, (0, -1)
    for level, title, page in toc:
        want = _norm(title)
        hit = None
        for i, b in enumerate(blocks):
            if b.page not in (page, page + 1) or (i, -1) < (after[0], -1):
                continue
            for j in range(len(b.lines)):
                if (i, j) <= after:
                    continue
                have = _norm(b.lines[j])
                bare = _norm(re.sub(r"^([IVX]+|[A-Z]|\d+(\.\d+)*)\.?\s+", "", b.lines[j]))
                if len(have) > 3 and (want.startswith(have) or want.startswith(bare) and len(bare) > 3
                                      or have.startswith(want) and len(have) < len(want) + 4):
                    hit = (i, j)
                    break
            if hit:
                break
        if hit:
            line = blocks[hit[0]].lines[hit[1]]
            m = RE_ROMAN.match(line) or RE_ARABIC.match(line) or RE_LETTER.match(line)
            m2 = RE_ROMAN.match(title) or RE_ARABIC.match(title)
            number = m[1] if m else m2[1] if m2 else None
            title = m2[2] if m2 else title
            if number and title.startswith(number + " "):  # LaTeX outlines: "I Introduction"
                title = title[len(number) + 1:]
            found[hit] = (level, number, title)
            after = hit
    if len(found) < 0.7 * len(toc):
        return {}
    for i, b in enumerate(blocks):  # outlines often leave out the abstract and references
        for j in range(len(b.lines)):
            name = _named(b.lines, j)
            if name and name != "Introduction" and name not in {t for _, _, t in found.values()}:
                found.setdefault((i, j), (1, None, name))
    return found


RE_SEC = re.compile(r"^SEC\.?\s*(\d{1,2})\s*[.,]\s*(\d{2})\s*[,.]?\s+(\S.{2,110})$")
RE_TOC = re.compile(r"^(?:Sec\.?\s*(\d{1,2})\s*[.,]\s*(\d{2})\s*[,.]?|CHAP\w*\s+(\d{1,2}|I)(?=\s+\w{2}))\s+(\S.*)$")


def _contents(lines) -> dict[tuple[int, int], str]:
    """Titles from the table of contents: in a scan they are usually read better than the headings."""
    titles: dict[tuple[int, int], str] = {}
    key = None
    for _, _, t in lines:
        if m := RE_TOC.match(t):
            key = (int(m[1]), int(m[2])) if m[1] else (1 if m[3] == "I" else int(m[3]), 0)
            if key in titles:
                key = None
                continue
            titles[key] = ""
            t = m[4]
        if key is None:
            continue
        text = re.split(r"\s*(?:[.,]\s*){3,}|\s[.,\s]*\d+$", t)[0].strip(" .,")
        titles[key] = f"{titles[key]} {text}".strip()
        if text != t.strip() or len(titles[key]) > 150:  # dots or a page number end the entry
            key = None
    return titles


def _headings_from_sec(blocks) -> dict[tuple[int, int], tuple[int, str | None, str]]:
    """Reports of the 1960s: 'CHAPTER 4' on a line of its own and 'SEC. 4.03, TITLE'. Made for scans:
    numbers must grow, but gaps are allowed, because some headings are unreadable."""
    lines = [(i, j, t) for i, b in enumerate(blocks) for j, t in enumerate(b.lines)]
    if sum(1 for *_, t in lines if RE_SEC.match(t)) < 10:
        return {}
    first = next(n for n, (*_, t) in enumerate(lines) if RE_SEC.match(t))
    titles = _contents(lines[:first])
    found, chapter, number, opening = {}, 0, 0, None
    for n, (i, j, t) in enumerate(lines):
        if re.match(r"CHAP\w*\s+[\dI ]{1,4}$", t):
            opening = (i, j)
        elif m := RE_SEC.match(t):
            c, k = int(m[1]), int(m[2])
            new = c != chapter
            if new and not (chapter == 0 or chapter < c <= chapter + 2 and k <= 4) or not new and not number < k <= number + 6:
                continue
            if new and opening:
                found[opening] = (1, str(c), titles.get((c, 0), f"Chapter {c}"))
            title, end = m[3].strip(" .,"), j + 1
            while end < len(blocks[i].lines) and end - j < 3 and blocks[i].lines[end].isupper():
                found[i, end] = None
                title, end = f"{title} {blocks[i].lines[end]}", end + 1
            found[i, j] = (2, f"{c}.{k:02d}", titles.get((c, k)) or title)
            chapter, number, opening = c, k, None
        elif chapter and _named(blocks[i].lines, j) in ("References", "Index"):
            found[i, j] = (2, None, _named(blocks[i].lines, j))
    return found


def _headings_from_numbers(blocks) -> dict[tuple[int, int], tuple[int, str | None, str]]:
    """Numbered headings. A number counts only if it continues the sequence, which rejects
    affiliations, author initials and list items."""
    lines = [(i, j, t) for i, b in enumerate(blocks) for j, t in enumerate(b.lines)
             if not RE_LEADERS.search(t)]
    chars = Counter()
    for b in blocks:
        for t, size in zip(b.lines, b.sizes):
            chars[size] += len(t)
    body = chars.most_common(1)[0][0] if chars else 0

    def big(i, j):
        return blocks[i].sizes[j] >= body + 1

    roman = sum(1 for *_, t in lines if (m := RE_ROMAN.match(t)) and m[1] in ("I", "II", "III"))
    starts = [n for n, (*_, t) in enumerate(lines)
              if re.match(r"^(I\.|1\.?)\s+introduction\b", t.replace("I NTRO", "INTRO"), re.I)]
    begin = starts[-1] if starts else 0
    def is_chapter(i, j, t):
        m = RE_CHAPTER.match(t)
        return m if m and len(t) < 90 and (not m[2] or m[2][0].isupper()) and (big(i, j) or not m[2]) else None

    chapters = sum(1 for i, j, t in lines if is_chapter(i, j, t)) >= 2
    by_font = chapters and sum(1 for i, j, t in lines if big(i, j) and RE_ARABIC.match(t)) >= 10
    if chapters:
        begin = 0
    found, top, sub, ended, title_at, title = {}, 0, [], False, None, None
    for n, (i, j, t) in enumerate(lines):
        if chapters and (m := is_chapter(i, j, t)):
            number = int(m[1]) if m[1].isdigit() else ROMAN.get(m[1].upper())
            if number == top + 1:
                top, sub, ended = number, [], False
                found[i, j] = (1, str(number), m[2])
                title_at = None if m[2] else (i, j)
                continue
        if title_at:  # the chapter title stands on the next line
            found[title_at] = (1, str(top), t)
            title_at, title = None, (i, j)
            continue
        if title:  # a chapter title may take several large lines
            if big(i, j) and blocks[i].page == blocks[title[0]].page and blocks[i].sizes[j] == blocks[title[0]].sizes[title[1]]:
                key = max(found)
                found[key] = (1, str(top), f"{found[key][2]} {t}")
                continue
            title = None
        t = re.sub(r"\b([A-Z]) (?=[A-Z]{2,})", r"\1", t)  # small caps: "I NTRODUCTION"
        if name := _named(blocks[i].lines, j):
            ended = ended or section_kind(name) == "references" and not chapters
            if chapters and top and section_kind(name) not in ("references", "index"):
                if name.startswith("Appendix"):
                    found[i, j] = (2, None, name)
            elif not (name == "Introduction" and starts):
                found[i, j] = (1, None, name)
                sub = []
            continue
        if _is_prose(blocks[i].lines, j):
            continue
        if n < begin or ended:
            continue
        if roman >= 2:
            if (m := RE_ROMAN.match(t)) and ROMAN.get(m[1]) == top + 1:
                top, sub = top + 1, [0]
                found[i, j] = (1, m[1], m[2])
            elif (m := RE_LETTER.match(t)) and top and sub and ord(m[1]) - 64 == sub[0] + 1 and len(t) < 90:
                sub = [sub[0] + 1]
                found[i, j] = (2, m[1], m[2])
        elif m := RE_ARABIC.match(t):
            parts = [int(x) for x in m[1].split(".")]
            if len(parts) == 1 and chapters or by_font and not big(i, j):
                continue
            if by_font and parts[0] == top and parts[1:] > sub:  # the font is proof enough: gaps are allowed
                sub = parts[1:]
                found[i, j] = (len(parts), m[1], m[2])
                continue
            if len(parts) == 1 and parts[0] == top + 1 and (top or not starts or n == begin):
                top, sub = parts[0], []
                found[i, j] = (1, m[1], m[2])
            elif len(parts) > 1 and parts[0] == top:
                rest = parts[1:]
                d = len(rest)
                if d <= len(sub) + 1 and rest[:-1] == sub[: d - 1] and rest[-1] == (sub[d - 1] if d <= len(sub) else 0) + 1:
                    sub = rest
                    found[i, j] = (d + 1, m[1], m[2])
    for (i, j), (level, number, name) in list(found.items()):  # a long title goes on in the next line
        b, end = blocks[i], j + 1
        while big(i, j) and end < len(b.lines) and b.sizes[end] == b.sizes[j] and (i, end) not in found:
            end += 1
        tail = b.lines[j + 1:end]
        if not tail or len(tail) > 2 or tail[-1].endswith((".", ":", ";", ",")):  # text, not a title
            continue
        for n in range(j + 1, end):
            found[i, n] = None
        name = " ".join([name, *tail]).strip()
        found[i, j] = (level, number, name)
    return found


def _join(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if re.search(r"[a-z]-$", text) and line[:1].islower():
            text = text[:-1] + line
        else:
            text = f"{text} {line}" if text else line
    return text


def _classify(lines: list[str]) -> str:
    if sum(1 for t in lines if RE_LEADERS.search(t)) >= max(1, 0.4 * len(lines)):
        return "contents"
    code = sum(1 for t in lines if re.search(r";\s*$|^%|^(for|if|else|end|elseif|function)\b.{0,60}$", t))
    if len(lines) >= 3 and code >= 0.4 * len(lines):
        return "code"
    words = sum(len(re.findall(r"[^\W\d_]{3,}", t)) for t in lines)
    if len(lines) >= 3 and words < 2.5 * len(lines):
        return "formula" if re.search(r"\(\d{1,3}[a-z]?\)$", lines[-1]) and "=" in " ".join(lines) else "fragment"
    if words < 3:
        return "formula" if "=" in " ".join(lines) else "fragment"
    return "paragraph"


def parse(path: Path, title: str = "") -> list[Section]:
    with pymupdf.open(path) as pdf:
        blocks = _drop_running_heads(_blocks(pdf), pdf)
        heads = _headings_from_outline(pdf, blocks) or _headings_from_sec(blocks) or _headings_from_numbers(blocks)

    sections = [Section(0, None, "Front matter", 1, "front")]
    table: Element | None = None  # a caption that still collects the cells below it

    def add(lines: list[str], block: _Block) -> None:
        nonlocal table
        if not lines:
            return
        elements, text = sections[-1].elements, _join(lines)
        if m := RE_CAPTION.match(text):
            is_table = m[1].lower().startswith("table")
            label = f"{'Table' if is_table else 'Fig.'} {m[2]}"
            element = Element("table" if is_table else "caption", "\n".join(lines) if is_table else text,
                              block.page, block.page, block.bbox, label)
            elements.append(element)
            table = element if is_table else None
            return
        kind = _classify(lines)
        if table and block.page == table.page and kind in ("fragment", "formula"):
            table.text += "\n" + "\n".join(lines)
            return
        table = None
        if kind == "paragraph":
            last = next((e for e in reversed(elements) if e.type == "paragraph"), None)
            if last and block.page - last.page_to <= 1 and text[:1].islower() and not re.search(r"[.!?:]$", last.text):
                last.text, last.page_to = _join([last.text, text]), block.page
                return
        elements.append(Element(kind, "\n".join(lines) if kind == "code" else text, block.page, block.page, block.bbox))

    for i, block in enumerate(blocks):
        rest: list[str] = []
        if re.match(r"\[1\]\s*\S", block.lines[0]) and block.page > 1 and sections[-1].kind != "references":
            sections.append(Section(1, None, "References", block.page, "references"))  # list without a heading
        for j, line in enumerate(block.lines):
            if (i, j) in heads:
                add(rest, block)
                rest, table = [], None
                if heads[i, j] is None:  # continuation of the title above
                    continue
                level, number, name = heads[i, j]
                sections.append(Section(level, number, name, block.page, section_kind(name)))
            else:
                rest.append(line)
        add(rest, block)
    return sections
