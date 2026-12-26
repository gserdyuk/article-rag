import pymupdf

from article_rag.parse import parse


def make(path, *pages):
    """Each page is a list of (y, font size, text) or (y, size, x, text)."""
    d = pymupdf.open()
    for lines in pages:
        p = d.new_page()
        for line in lines:
            y, size, x, text = line if len(line) == 4 else (*line[:2], 72, line[2])
            p.insert_text((x, y), text, fontsize=size)
    d.save(path)
    d.close()
    return path


def heads(path):
    return [(s.level, s.number, s.title) for s in parse(path) if s.level]


def test_article_with_affiliations_and_wrapped_sentence(tmp_path):
    path = make(tmp_path / "a.pdf", [
        (110, 10, "2 University of Somewhere, Department of Physics"),
        (150, 10, "I. INTRODUCTION"), (170, 10, "This filter is described in many other articles."),
        (210, 10, "II. DESIGN"), (222, 10, "A. Layout"), (240, 10, "The resonators are folded to save substrate area."),
        (280, 10, "III. MEASUREMENTS"), (292, 10, "The loss is shown below, which supports our"), (304, 10, "Conclusion"),
        (350, 10, "REFERENCES"), (370, 10, "IV. Someone, A book about filters, 1999."),
    ])
    assert heads(path) == [(1, "I", "INTRODUCTION"), (1, "II", "DESIGN"), (2, "A", "Layout"),
                           (1, "III", "MEASUREMENTS"), (1, None, "References")]


def test_book_chapters_are_found_by_font(tmp_path):
    chapter = lambda n, *title: [(120, 24, f"CHAPTER {n}"), *[(160 + 30 * i, 28, t) for i, t in enumerate(title)],
                                 (250, 10, f"{n}.1 Loss . . . . . . . . . . . 11")]
    section = lambda y, number, title: [(y, 13, 72, number), (y, 13, 120, title),
                                        (y + 20, 10, "Chapter 2 describes the filters and the 2.7 GHz band.")]
    body = lambda n: [x for i in range(1, 7) for x in section(200 + 60 * i, f"{n}.{i}", f"Topic {i}")]
    path = make(tmp_path / "b.pdf", chapter(1, "Filters"), body(1), chapter(2, "Noise, Distortion", "and Range"), body(2))
    found = heads(path)
    assert [h for h in found if h[0] == 1] == [(1, "1", "Filters"), (1, "2", "Noise, Distortion and Range")]
    assert [h[1] for h in found if h[0] == 2] == [f"{n}.{i}" for n in (1, 2) for i in range(1, 7)]


def test_table_keeps_its_rows(tmp_path):
    path = make(tmp_path / "t.pdf", [
        (150, 10, "Table 1"), (165, 10, 72, "L1"), (165, 10, 150, "4.7 nH"), (180, 10, 72, "C1"), (180, 10, 150, "2.2 pF")])
    table = next(e for s in parse(path) for e in s.elements if e.type == "table")
    assert table.label == "Table 1" and "L1 4.7 nH" in table.text and "C1 2.2 pF" in table.text


def test_scanned_report_takes_titles_from_the_contents(tmp_path):
    toc = [(100, 10, "CHAPTER 4 PROTOTYPE FILTERS ........ 83")] + [
        (100 + 15 * k, 10, f"Sec. 4.{k:02d}, Readable title {k} . .. ........ {80 + k}") for k in range(1, 13)]
    body = [(100, 10, "CHAPTER 4")] + [x for k in range(1, 13) if k != 5 for x in (
        (100 + 45 * k, 10, f"SEC. 4.{k:02d}, REAIIABLE TITI.E"),
        (122 + 45 * k, 10, "The prototype is described in Sec. 4.02 of this chapter."))]
    path = make(tmp_path / "s.pdf", toc, body)
    assert heads(path) == [(1, "4", "PROTOTYPE FILTERS")] + [
        (2, f"4.{k:02d}", f"Readable title {k}") for k in range(1, 13) if k != 5]
