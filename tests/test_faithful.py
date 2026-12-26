from article_rag.answer import Answer
from article_rag.evalset import Question
from article_rag.evaluate import answers_report
from article_rag.faithful import Verdict, Verdicts, around, check_all
from test_answer import PAGE, Claude, ask, reply
from test_passages import library


def verdicts(*supports):
    return Verdicts(verdicts=[Verdict(statement=n, support=s, problem="why" if s == "no" else None)
                              for n, s in supports])


def answered(tmp_path):
    store = library(tmp_path, PAGE)
    return store, ask(store, Claude(reply("substrate is 0.51 mm thick", more=["Coupling matrix number 0"])),
                      "coupling matrix")


def test_judge_sees_statements_quotes_and_the_text_around(tmp_path):
    store, a = answered(tmp_path)
    judge = Claude(verdicts((2, "no"), (1, "quote")))
    check = check_all(store, [a, Answer("refused")], judge)[0]
    assert [v.support for v in check.verdicts] == ["quote", "no"] and check.cost == 0.01  # back in order
    assert len(judge.prompts) == 1  # nothing to check in a refusal
    assert "substrate is 0.51 mm thick</quote>" in judge.prompts[0] and "II. DESIGN" in judge.prompts[0]
    text = answers_report([Question("a", "q", [{}])], [a], [check])
    assert "NOT PROVED: why" in text and "not proved: 1 of 2" in text


def test_text_around_a_quote_is_limited(tmp_path):
    store, a = answered(tmp_path)
    r = a.statements[0][1][0]
    assert r.quote in around(store, r, 10) and "1.3 dB" not in around(store, r, 10)
    assert "1.3 dB" in around(store, r, 10**6)


def test_missing_verdict_and_failed_request_are_errors(tmp_path):
    store, a = answered(tmp_path)
    for bad in (verdicts((1, "quote")), RuntimeError("refusal")):
        check = check_all(store, [a], Claude(bad))[0]
        assert check.error and not check.verdicts
