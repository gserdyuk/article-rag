"""Fit the circuit of a card to a mask and estimate the yield. Free, no requests; the cards are not changed.

    python scripts/optimize_card.py arxiv:2606.29790#1 --goal return_loss:135:165:15 --goal rejection:200:220:40 --tolerance 2

A goal is WHAT:FROM:TO:DB, frequencies in GHz; WHAT is loss (at most), return_loss or rejection (at least).
With "!" after the number the goal must hold but gets no extra margin."""
import argparse
import sys
import time

from article_rag import cards
from article_rag.optimize import Goal, Problem, optimize, yield_


def goal(text: str) -> Goal:
    what, start, stop, level = text.split(":")
    if what not in ("loss", "return_loss", "rejection"):
        raise ValueError(what)
    return Goal(what, float(start) * 1e9, float(stop) * 1e9, float(level.rstrip("!")), weight=0 if level.endswith("!") else 1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("card")
    ap.add_argument("--goal", type=goal, action="append", required=True)
    ap.add_argument("--only", help="names of the elements that may change, separated by commas")
    ap.add_argument("--span", type=float, default=10, help="a value may change at most this many times")
    ap.add_argument("--coil-q", type=float)
    ap.add_argument("--capacitor-q", type=float)
    ap.add_argument("--tolerance", type=float, help="percent, for the yield")
    args = ap.parse_args()
    facts = cards.load(cards.shown_dir())[args.card].facts
    loss = {"coil_q": args.coil_q, "capacitor_q": args.capacitor_q}
    start = time.perf_counter()
    fit = optimize(facts, args.goal, args.only.split(",") if args.only else None, span=args.span, **loss)
    print(f"margin {Problem(facts, args.goal, **loss).margin(facts):.2f} -> {fit.margin:.2f} dB in {time.perf_counter() - start:.1f} s")
    for name, (a, b) in fit.changed.items():
        print(f"  {name}: {a:.4g} -> {b:.4g} ({(b / a - 1) * 100:+.1f} %)")
    if args.tolerance:
        t = dict.fromkeys(("L", "C", "z0", "deg"), args.tolerance / 100)
        for name, f in (("before", facts), ("after", fit.facts)):
            share, margins = yield_(f, args.goal, t, **loss)
            print(f"yield {name}: {share:.0%} at ±{args.tolerance:g} %, median margin {sorted(margins)[len(margins) // 2]:.2f} dB")


if __name__ == "__main__":
    main()
