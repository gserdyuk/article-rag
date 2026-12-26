from types import SimpleNamespace as N

from article_rag import quality
from article_rag.evaluate import Score


def test_search_results_are_kept_and_misses_come_first(tmp_path):
    path = tmp_path / "results.json"
    scores = {"a": Score(1, 0.2, 1), "b": Score(0, 0, None), "c": Score(1, 0.2, 3)}
    results = {v: scores for v in quality.VARIANTS}
    quality.save("answers", {"asked": 1}, path)
    quality.save("search", quality.search_part(results, 5, {"a": "A?", "b": "B?", "c": "C?"}), path)
    kept = quality.load(path)
    assert kept["answers"]["asked"] == 1 and kept["search"]["date"]
    assert quality.questions_table(kept["search"])["first right place"].tolist() == ["not found", "3", "1"]
    table = quality.variants_table(kept["search"])
    assert len(table) == 16 and table["used"].sum() == 4
    assert table[(table["metric"] == "hit@5")]["value"].round(2).tolist() == [0.67] * 4


def test_answers_are_counted_and_a_failed_request_is_not_a_refusal():
    questions = [N(where=[1]), N(where=[]), N(where=[])]
    reply = lambda outcome, error=None: N(outcome=outcome, error=error, rejected=[], cost=0.1)
    checks = [N(verdicts=[N(support="quote"), N(support="no"), N(support="context")], error=None, cost=0.05)]
    part = quality.answers_part(questions, [reply("full"), reply("none"), reply("none", "timeout")], checks)
    assert (part["answered"], part["refused"], part["unanswerable"]) == (1, 1, 2)
    assert (part["proved"], part["statements"], part["failed_requests"], part["cost"]) == (2, 3, 1, 0.35)
    assert "correct" not in part  # a program cannot know it
