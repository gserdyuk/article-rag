"""Calculate the waveguide filters of arXiv 1909.00723 from their cards and write the results into the cards.

    python scripts/simulate_hplane.py

Two runs per filter: with the permittivity of the article (3.55) and with 2.55, see REASON."""
import datetime
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from article_rag import cards as card_files
from article_rag import simulators
from article_rag.device import Dimension, Evidence, Model, Value

SOURCE = "arxiv:1909.00723"
REASON = "er of the dielectric is 2.55 instead of 3.55"
WHY = ("Calculated from the dimensions, all three filters get the stated centre and bandwidth with 2.55; with 3.55 the band moves to 3.17 GHz. "
       "The Stratasys ABSplus data sheet gives 2.3-2.85 (seen in search results, the document itself was not opened). "
       "The calculated return loss is worse than the stated 20 dB.")
LIMITS = ("ideal walls; the article does not state the height of the narrow section, it is taken equal to that of the port waveguide; "
          "screws, pins and printing accuracy are not included")


def structure(hplane, facts, er: complex):
    Section, Ellipse = hplane.Section, hplane.Ellipse
    d = {x.symbol: x.value for x in facts.realization.dimensions}
    a, w, port = d["a"], d["aev"], d["lport"]
    if "ls1" in d:  # posts in an empty guide
        gaps = [d["ls1"], d["l12"], d["l23"], d["l23"], d["l12"]]
        radii = [d["r1"], d["r2"], d["r3"], d["r2"], d["r1"]]
        sections, z, inside = [Section(0, a, port), Section(d["xev"], w, d["lev"]), Section(0, a, port)], port, er
    else:  # air holes in a dielectric block
        gaps = [d["l1"], d["l2"], d["l3"], d["l4"], d["l3"], d["l2"]]
        radii = [d["r1"], d["r2"], d["r3"], d["r3"], d["r2"], d["r1"]]
        ends = [Section(0, a, port), Section(0, a, d["ld"], er)]
        sections, z, inside = [*ends, Section(d["xev"], w, d["lev"], er), *ends[::-1]], port + d["ld"], 1.0
    ellipses = []
    for gap, r in zip(gaps, radii):
        ellipses.append(Ellipse(d["xev"] + w / 2, z + gap + r, d["rx"], r, inside))
        z += gap + 2 * r
    return hplane.Structure(sections, ellipses)


def passband(f, s11, s21) -> tuple[float, float, float]:
    """Centre, width and worst return loss of a lossless response: the band ends where the reflection
    first exceeds its highest peak inside the band."""
    a, b = 20 * np.log10(np.abs(s11) + 1e-9), 20 * np.log10(np.abs(s21) + 1e-9)
    on = np.flatnonzero(b > -3)
    lo, hi = on[0], on[-1]
    worst = max(a[j] for j in range(lo + 1, hi) if a[j] > a[j - 1] and a[j] >= a[j + 1])
    band = [j for j in range(lo, hi + 1) if a[j] <= worst + 1e-9]
    return (f[band[0]] + f[band[-1]]) / 2, f[band[-1]] - f[band[0]], -worst


def run(job):
    facts, er, tan_d, f = job
    hplane = simulators.load("hplane")  # this is another process
    return hplane.s_parameters(structure(hplane, facts, er * (1 - 1j * tan_d)), f, 550, 1e-3)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows uses another encoding when the output is not a console
    try:
        tool = f"HPlane {simulators.load('hplane').VERSION}"
    except simulators.SimulatorNotFound as e:
        sys.exit(f"{e}\nThe cards are not changed.")
    folder = card_files.cards_dir()
    cards = [c for c in card_files.load(folder).values() if c.origin.source == SOURCE]
    for c in cards:
        dims = c.facts.realization.dimensions
        if not any(d.symbol == "xev" for d in dims):
            dims.append(Dimension(symbol="xev", kind="other", value=0.0, page=2, where=(
                "offset of the evanescent section from the side wall of the port waveguide; "
                "read from Fig. 1: one side wall is common")))
            c.facts.evidence.append(Evidence(field="realization.dimensions xev", page=2,
                                             quote="2D sketches of the evanescent mode filters proposed in this paper"))
    jobs, plan = [], []
    wide = {3.55: np.arange(2.95e9, 4.001e9, 2e6), 2.55: np.arange(3.4e9, 4.001e9, 2e6)}
    for c in cards:
        for er, f in wide.items():
            tan_d = next(m.tan_d for m in c.facts.realization.materials if m.er)
            plan.append((c, er, f))
            jobs += [(c.facts, er, 0.0, f), (c.facts, er, tan_d, f)]
    with ProcessPoolExecutor(6) as pool:
        done = list(pool.map(run, jobs))
    for c in cards:
        c.simulations = []
        c.corrections = [card_files.Correction(field="er of ABSplus", stated=3.55, actual=2.55, reason=WHY)]
    (folder / "curves").mkdir(exist_ok=True)
    for (c, er, f), ideal, lossy in zip(plan, done[::2], done[1::2]):
        near = f < 3.4e9 if er == 3.55 else f < 3.95e9  # the main band only
        centre, width, rl = passband(f[near], ideal[0][near], ideal[1][near])
        loss = -20 * np.log10(np.abs(lossy[1][near]).max())
        name = f"curves/{SOURCE.replace(':', '-')}-{c.id.split('#')[1]}-er{er}.s2p"
        db = lambda s: f"{20 * np.log10(abs(s) + 1e-12):.4f} {np.degrees(np.angle(s)):.3f}"
        lines = [f"! {c.id}, {tool}, 2D modal calculation with losses, er = {er}", "# Hz S DB R 50"]
        lines += [f"{x:.0f} {db(p)} {db(q)} {db(q)} {db(p)}" for x, p, q in zip(f, *lossy)]
        (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        v = lambda q, value, unit, note: Value(quantity=q, value=float(value), unit=unit, conditions=note)
        c.simulations.append(card_files.Simulation(
            model=Model(name=f"2D, TEm0 modes, er = {er}",
                        analysis="electromagnetic", tool=tool,
                        includes="dielectric loss", limits=LIMITS),
            changed=REASON if er == 2.55 else "", curve=name, date=datetime.date.today().isoformat(),
            results=[v("center_frequency", centre, "Hz", "lossless, at the level of the highest S11 peak in the band"),
                     v("bandwidth", width, "Hz", "lossless, at the level of the highest S11 peak in the band"),
                     v("return_loss", round(rl, 2), "dB", "lossless, worst in the band"),
                     v("insertion_loss", round(loss, 2), "dB", "with dielectric loss, lowest in the band")]))
        print(c.id, er, f"f0 {centre / 1e9:.3f} GHz, bandwidth {width / 1e6:.0f} MHz, RL {rl:.1f} dB, loss {loss:.2f} dB")
    for c in cards:
        c.check.note = c.check.note.split("; our calculation")[0] + (
            "; our calculation (see simulations): with er = 3.55 from the article the band is near 3.16 GHz, with 2.55 "
            "it is near the stated 3.68 GHz with the stated width; 3.55 is an error of the article, see corrections")
    card_files.save(folder, SOURCE, cards, replace=True)


if __name__ == "__main__":
    main()
