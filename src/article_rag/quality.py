"""Results of `python -m article_rag eval` kept in a file, and their charts for the web page.

The file is in git: the page shows the measured quality without the articles, the model and a Claude key."""
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd

from .cards import ROOT

RESULTS = ROOT / "eval/results.json"
USED = ("translation", "passages")  # how the page and `answer` search
VARIANTS = {
    ("translation", "passages"): "English, sections",
    ("translation", "fragments"): "English, fragments",
    ("original", "passages"): "as asked, sections",
    ("original", "fragments"): "as asked, fragments",
}
METRICS = {
    "hit": ("hit@{k}", "Share of questions with at least one right section among the first {k} places."),
    "recall": ("recall@{k}", "Share of all right sections that the first {k} places contain."),
    "precision": ("precision@{k}", "Share of the first {k} places that are right. Most questions have only one or two "
                                   "right sections, so this number stays low even for a good search."),
    "mrr": ("MRR", "How high the first right place is: 1 if it is always first, 0.5 if it is always second."),
}


def load(path: Path = RESULTS) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(part: str, data: dict, path: Path = RESULTS) -> None:
    """Replaces one part, "search" or "answers", and keeps the other."""
    kept = load(path) | {part: {"date": date.today().isoformat()} | data}
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def search_part(results: dict, k: int, wording: dict[str, str]) -> dict:
    """`results` as evaluate.run returns them; `wording`: question id -> the text that was searched for."""
    from .evaluate import summary
    return {"k": k,
            "variants": [{"language": language, "unit": unit}
                         | {m: round(v, 4) for m, v in summary(list(scores.values())).items()}
                         for (language, unit), scores in results.items()],
            "questions": [{"id": i, "question": wording[i], "place": s.first} for i, s in results[USED].items()]}


def variants_table(search: dict) -> pd.DataFrame:
    rows = []
    for v in search["variants"]:
        for m, (name, _) in METRICS.items():
            rows.append({"search": VARIANTS[v["language"], v["unit"]], "metric": name.format(k=search["k"]),
                         "value": v[m], "used": (v["language"], v["unit"]) == USED})
    return pd.DataFrame(rows)


def variants_chart(data: pd.DataFrame, colour: str) -> alt.FacetChart:
    """One panel per metric; the variant in use is coloured, the others are grey."""
    base = alt.Chart(data).encode(
        x=alt.X("value:Q", title=None, scale=alt.Scale(domain=[0, 1.12]), axis=alt.Axis(values=[0, 0.5, 1], format=".1f")),
        y=alt.Y("search:N", title=None, sort=list(VARIANTS.values()), axis=alt.Axis(labelLimit=150)),
        tooltip=["search", "metric", alt.Tooltip("value:Q", format=".2f")])
    bars = base.mark_bar(cornerRadiusEnd=4, size=16).encode(
        color=alt.condition("datum.used", alt.value(colour), alt.value("#8a8a8a")))
    text = base.mark_text(align="left", dx=5, color="#8a8a8a").encode(text=alt.Text("value:Q", format=".2f"))
    return alt.layer(bars, text).properties(width=170, height=120).facet(
        facet=alt.Facet("metric:N", title=None, sort=[n for n in dict.fromkeys(data["metric"])]), columns=2)


def questions_table(search: dict) -> pd.DataFrame:
    """Misses first, then the lowest places."""
    rows = sorted(search["questions"], key=lambda q: -(q["place"] or 99))
    return pd.DataFrame([{"first right place": str(q["place"] or "not found"), "question, as searched": q["question"]}
                         for q in rows])


def answers_part(questions: Sequence, answers: Sequence, checks: Sequence) -> dict:
    """What a program can count. `correct` is added by hand after the answers are compared with the expected ones."""
    asked = [a for q, a in zip(questions, answers) if q.where]
    others = [a for q, a in zip(questions, answers) if not q.where]
    verdicts = [v.support for c in checks for v in c.verdicts]
    return {"asked": len(asked), "answered": sum(a.outcome != "none" for a in asked),
            "unanswerable": len(others), "refused": sum(a.outcome == "none" and not a.error for a in others),
            "statements": len(verdicts), "proved": sum(v != "no" for v in verdicts),
            "without_quote": sum(len(a.rejected) for a in answers),
            "failed_requests": sum(x.error is not None for x in [*answers, *checks]),
            "cost": round(sum(x.cost for x in [*answers, *checks]), 2)}
