import pytest

from article_rag.answer import Reply, answer_all, show
from article_rag.evalset import Question, Target
from article_rag.evaluate import answers_report
from article_rag.faithful import Check
from article_rag.retriever import PassageRetriever
from test_passages import library, lines, text

PAGE = [(110, 10, "I. INTRODUCTION"), *lines(125, text(16, "Hairpin filter")),
        (300, 10, "II. DESIGN"), (315, 10, "The substrate is 0.51 mm thick."), *lines(330, text(16, "Coupling matrix")),
        (500, 10, "A. Layout"), *lines(515, text(16, "Folded resonator")),
        (690, 10, "III. MEASUREMENTS"), (705, 10, "The measured loss is 1.3 dB.")]


def reply(quote=None, outcome="full", look_in=(), source=1, more=()):
    statements = [{"text": f"says: {q}", "citations": [{"source": source, "quote": q}]} for q in [quote, *more] if q]
    return Reply(statements=statements, outcome=outcome, look_in=list(look_in))


class Claude:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, 0.01


def ask(store, claude, question="hairpin filter", allowed=("public",), **kw):
    return answer_all(PassageRetriever(store, allowed=allowed, k=1), [question], ask=claude, **kw)[0]


def test_answer_cites_section_and_page(tmp_path):
    a = ask(library(tmp_path, PAGE), Claude(reply("Hairpin filter number 0 is described")))
    r = a.statements[0][1][0]
    assert (a.outcome, a.stage, r.section, r.page) == ("full", 1, "I. INTRODUCTION", 1)
    assert "[1]" in show(a) and "p. 1" in show(a)


def test_whole_article_is_read_only_when_passages_are_not_enough(tmp_path):
    claude = Claude(reply(outcome="none", look_in=[1]), reply("measured loss is 1.3 dB"))
    a = ask(library(tmp_path, PAGE), claude)
    assert "1.3 dB" not in claude.prompts[0] and "1.3 dB" in claude.prompts[1]
    assert (a.outcome, a.stage, a.statements[0][1][0].section) == ("full", 2, "III. MEASUREMENTS")
    assert a.cost == pytest.approx(0.02)


def test_refusal_after_the_whole_article(tmp_path):
    claude = Claude(reply(outcome="none"), reply(outcome="none"))
    a = ask(library(tmp_path, PAGE), claude)
    assert a.outcome == "none" and len(claude.prompts) == 2 and "no answer" in show(a)


def test_book_goes_to_the_subchapter_and_then_to_the_chapter(tmp_path):
    store = library(tmp_path, PAGE)
    with store.db:
        store.db.execute("UPDATE source SET type = 'book'")
    claude = Claude(*[reply(outcome="none", look_in=[1])] * 2, reply("substrate is 0.51 mm thick"))
    a = ask(store, claude, "folded resonator layout")
    assert "Section: II. DESIGN > A. Layout" in claude.prompts[1] and "Coupling" not in claude.prompts[1]
    assert "Coupling" in claude.prompts[2] and "1.3 dB" not in claude.prompts[2]  # the chapter is the limit
    assert (a.outcome, a.stage) == ("full", 3)


def test_invented_quote_is_dropped_and_is_not_an_answer(tmp_path):
    bad = "measured loss is 0.3 dB"
    a = ask(library(tmp_path, PAGE), Claude(reply(bad), reply("measured loss is 1.3 dB", more=[bad])))
    assert a.outcome == "partial" and len(a.statements) == 1 and len(a.rejected) == 2
    a = ask(library(tmp_path / "b", PAGE), Claude(reply(bad, source=7), reply(bad)))
    assert a.outcome == "none"


def test_partial_answer_survives_a_failure_later(tmp_path):
    store = library(tmp_path, PAGE)
    a = ask(store, Claude(reply("Hairpin filter number 0", outcome="partial"), RuntimeError("refusal")))
    assert a.outcome == "partial" and a.error
    a = ask(store, Claude(RuntimeError("refusal")))
    assert a.outcome == "none" and "error" in show(a)


def test_internal_text_is_not_sent_without_permission(tmp_path):
    store, claude = library(tmp_path, PAGE, access="internal"), Claude(reply("Hairpin filter number 0"))
    assert ask(store, claude).outcome == "none" and not claude.prompts  # not even visible
    with pytest.raises(PermissionError):
        ask(store, claude, allowed=("public", "internal"))
    assert ask(store, claude, allowed=("public", "internal"), send_internal=True).outcome == "full"


def test_report_counts_refusals(tmp_path):
    a = ask(library(tmp_path, PAGE), Claude(reply("Hairpin filter number 0")))
    r = a.statements[0][1][0]
    good = Question("a", "q", [{}], targets=[Target(r.doc, r.section_ord, "", 1)])
    text = answers_report([good, Question("b", "q", [])], [a, a], [Check(), Check()])
    assert "right section" in text and "answered: 1 of 1" in text and "corpus: 0 of 1" in text
