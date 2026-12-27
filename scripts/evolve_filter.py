"""Look for circuits of L and C that meet a mask. Free, no requests. All tries go to data/evolution/.

    python scripts/evolve_filter.py --goal loss:0.001:1:1 --goal rejection:1.5:5:30
    python scripts/evolve_filter.py --goal return_loss:0.95:1.05:15 --goal rejection:0.5:0.8:30 --goal rejection:1.25:2:30 --coil-q 100

Goals are written as in optimize_card.py, frequencies in GHz. The result is the best circuit for every number of elements."""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from optimize_card import goal

from article_rag import cards
from article_rag.evolve import evolve, file_journal, from_facts, to_facts
from article_rag.optimize import Problem


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", type=goal, action="append", required=True)
    ap.add_argument("--start", help="id of a card with a full L and C circuit; by default one coil and one capacitor")
    ap.add_argument("--most", type=int, default=8, help="number of elements, at most")
    ap.add_argument("--tries", type=int, default=600, help="number of circuits, for every seed")
    ap.add_argument("--seeds", type=int, default=2, help="independent searches: chance matters a lot")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--nh", default="0.5:50", help="smallest and largest coil, nanohenry (%(default)s)")
    ap.add_argument("--pf", default="0.3:50", help="smallest and largest capacitor, picofarad (%(default)s)")
    ap.add_argument("--coil-q", type=float)
    ap.add_argument("--capacitor-q", type=float)
    args = ap.parse_args()
    start = [from_facts(cards.load(cards.shown_dir())[args.start].facts)] if args.start else None
    loss = {"coil_q": args.coil_q, "capacitor_q": args.capacitor_q}
    limits = {k: tuple(float(x) * unit for x in text.split(":")) for k, text, unit in (("L", args.nh, 1e-9), ("C", args.pf, 1e-12))}
    folder = cards.ROOT / "data" / "evolution"
    folder.mkdir(parents=True, exist_ok=True)
    path, began, best = folder / time.strftime("%Y%m%d-%H%M%S.jsonl"), time.perf_counter(), {}
    with ProcessPoolExecutor(args.workers) as pool:
        for seed in range(args.seeds):
            found = evolve(args.goal, start, most_elements=args.most, tries=args.tries, seed=seed, pool=pool, limits=limits,
                           journal=file_journal(path), **loss)
            for n, f in found.items():
                if n not in best or f.margin > best[n].margin:
                    best[n] = f
    fine = [type(g)(g.what, g.start, g.stop, g.level, g.weight, 1001) for g in args.goal]
    print(f"{time.perf_counter() - began:.0f} s, journal {path}")
    for n, f in sorted(best.items()):
        facts = to_facts(f.parts, (50, 50))
        print(f"\n{n} elements: margin {Problem(facts, fine, **loss).margin(facts):.2f} dB")
        for e in facts.circuit.elements:
            p = e.params[0]
            print(f"  {e.name} {e.nodes[0]}-{e.nodes[1]} {p.value * (1e9 if e.kind == 'L' else 1e12):.4g} {'nH' if e.kind == 'L' else 'pF'}")


if __name__ == "__main__":
    main()
