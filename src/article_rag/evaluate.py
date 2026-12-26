"""Search quality on the evaluation set: python -m article_rag eval

A result is right if its text covers a right section: the same file and the same position in it.
Questions without an answer in the corpus are left out: search always finds something, refusing is the job
of the answering step."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean

from .answer import Answer
from .evalset import Question
from .faithful import Check
from .metrics import precision_at_k, recall_at_k
from .retriever import PassageRetriever
from .store import ArticleStore

Key = tuple[str, int]  # file, position of the section


@dataclass
class Score:
    recall: float
    precision: float
    first: int | None  # place of the first right result, from 1


def score(found: Sequence[set[Key]], relevant: set[Key], k: int) -> Score:
    """`found`: for every result, the sections its text covers."""
    top = found[:k]
    covered = [key for keys in top for key in keys]
    right = [n for n, keys in enumerate(top) if keys & relevant]
    return Score(recall_at_k(covered, relevant, len(covered)), precision_at_k(range(len(top)), set(right), k),
                 right[0] + 1 if right else None)


def summary(scores: Sequence[Score]) -> dict[str, float]:
    return {"hit": mean(s.first is not None for s in scores), "recall": mean(s.recall for s in scores),
            "precision": mean(s.precision for s in scores), "mrr": mean(1 / s.first if s.first else 0 for s in scores)}


def check_index(store: ArticleStore, questions: Sequence[Question]) -> None:
    """Positions are compared, so the index must come from the same parse of the same files."""
    for q in questions:
        for t in q.targets:
            row = store.db.execute("SELECT number, title FROM section WHERE doc = ? AND ord = ?", (t.doc, t.ord)).fetchone()
            if not row or not t.title.endswith(row["title"].strip()):
                raise ValueError(f"{q.id}: the index does not match {t.doc}, run sync")


def run(store: ArticleStore, questions: Sequence[Question], translate: Callable[[str], str] | None,
        allowed: Sequence[str] = ("public",), k: int = 5) -> dict[tuple[str, str], dict[str, Score]]:
    """(language, unit) -> question id -> score. Without `translate` only the original wording is tried."""
    questions = [q for q in questions if q.where]
    check_index(store, questions)
    wording = {"original": {q.id: q.q for q in questions}}
    if translate:
        from .translate import is_english
        wording["translation"] = {q.id: translate(q.q) for q in questions}
        failed = [i for i, text in wording["translation"].items() if not is_english(text)]
        if failed:  # otherwise the comparison would quietly mix both variants
            raise RuntimeError(f"not translated: {failed}")

    def fragments(query) -> list[set[Key]]:
        chunks = [h.chunk for h in store.search(query, allowed, k)]
        return [{(c.doc, store.db.execute("SELECT ord FROM section WHERE id = ?", (c.section_id,)).fetchone()[0])}
                for c in chunks]

    retriever = PassageRetriever(store, allowed=allowed, k=k)

    def passages(query) -> list[set[Key]]:
        return [{(n.metadata["doc"], s) for s in n.metadata["sections"]} for n in retriever.retrieve(query)]

    out = {}
    for language, texts in wording.items():
        for unit, search in (("fragments", fragments), ("passages", passages)):
            out[language, unit] = {
                q.id: score(search(texts[q.id]), {(t.doc, t.ord) for t in q.targets}, k) for q in questions}
    return out


def report(results: dict[tuple[str, str], dict[str, Score]], k: int) -> str:
    lines = [f"{'':24}{f'hit@{k}':>10}{f'recall@{k}':>11}{f'precision@{k}':>13}{'MRR':>7}"]
    for (language, unit), scores in results.items():
        s = summary(list(scores.values()))
        lines.append(f"{language + ', ' + unit:24}{s['hit']:>10.2f}{s['recall']:>11.2f}{s['precision']:>13.2f}{s['mrr']:>7.2f}")
    variants = [v for v in results if v[1] == "passages"]
    lines += ["", "Place of the first right passage ('-' = not found):",
              f"{'':24}" + "".join(f"{v[0]:>13}" for v in variants)]
    for i in results[variants[0]]:
        lines.append(f"{i:24}" + "".join(f"{results[v][i].first or '-':>13}" for v in variants))
    return "\n".join(lines)


def answers_report(questions: Sequence[Question], answers: Sequence[Answer], checks: Sequence[Check]) -> str:
    """What a program can check. Whether an answer is right is decided by a person who compares it with `expected`."""
    lines, asked = [], [(q, a) for q, a in zip(questions, answers) if q.where]
    for q, a, c in zip(questions, answers, checks):
        right = {(t.doc, t.ord) for t in q.targets}
        cited = {(r.doc, r.section_ord) for _, refs in a.statements for r in refs}
        place = "-" if not cited else "right section" if cited & right else (
            "right source" if {d for d, _ in cited} & {d for d, _ in right} else "other source")
        lines += [f"\n### {q.id}: {a.outcome}, stage {a.stage}, {place}, ${a.cost:.3f}", f"question: {q.q}",
                  f"expected: {q.answer or 'refusal'}"]
        for n, (text, refs) in enumerate(a.statements):
            lines += [f"answer:   {text}"] + [f"          {r.section}, p. {r.page}: {r.quote}" for r in refs]
            if c.verdicts:
                v = c.verdicts[n]
                lines.append(f"          proved by: {v.support}" if v.support != "no" else f"          NOT PROVED: {v.problem}")
        lines += [f"error of the check: {c.error}"] if c.error else []
        lines += [f"rejected: {text}" for text in a.rejected] + ([f"error: {a.error}"] if a.error else [])
    refused = [a.outcome == "none" and not a.error for q, a in zip(questions, answers) if not q.where]
    verdicts = [v.support for c in checks for v in c.verdicts]
    lines += ["", f"answered: {sum(a.outcome != 'none' for _, a in asked)} of {len(asked)}, "
                  f"full: {sum(a.outcome == 'full' for _, a in asked)}",
              "by stage: " + ", ".join(f"{s}: {sum(a.stage == s and a.outcome != 'none' for _, a in asked)}" for s in (1, 2, 3)),
              f"refused without an answer in the corpus: {sum(refused)} of {len(refused)}",
              f"statements without a real quote: {sum(len(a.rejected) for a in answers)}",
              f"statements proved by the quote: {verdicts.count('quote')}, with the text around it: "
              f"{verdicts.count('context')}, not proved: {verdicts.count('no')} of {len(verdicts)}",
              f"failed requests: {sum(x.error is not None for x in [*answers, *checks])}",
              f"cost: answers ${sum(a.cost for a in answers):.2f}, check ${sum(c.cost for c in checks):.2f}"]
    return "\n".join(lines)
