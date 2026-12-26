"""Evaluation metrics that need no LLM judge."""
import math


def recall_at_k(found: list, relevant: set, k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(set(found[:k]) & relevant) / len(relevant)


def precision_at_k(found: list, relevant: set, k: int) -> float:
    return len(set(found[:k]) & relevant) / k


def field_scores(predicted: dict, truth: dict, rel_tol: float = 0.02) -> dict[str, str]:
    """Verdict per field. 'invented' (truth is None, a value was given) is kept apart from 'wrong'."""

    def same(p, t):
        if isinstance(t, (int, float)) and isinstance(p, (int, float)):
            return math.isclose(p, t, rel_tol=rel_tol)
        return str(p).strip().lower() == str(t).strip().lower()

    out = {}
    for name, t in truth.items():
        p = predicted.get(name)
        if t is None:
            out[name] = "correct" if p is None else "invented"
        elif p is None:
            out[name] = "missed"
        else:
            out[name] = "correct" if same(p, t) else "wrong"
    return out
