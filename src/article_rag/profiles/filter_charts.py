"""Charts of the filter profile: data taken from cards and Altair figures. No calls to Claude, no web page here."""
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd

from ..cards import Card
from ..circuit import port_ohm, s21
from .filters import FilterFacts, coupling_s, loss_db

# The first word that occurs in the technology or layout decides. The order matters: "CPW" before "microstrip".
FAMILIES = {
    "coplanar line": ("cpw", "coplanar"),
    "acoustic (BAW, FBAR)": ("baw", "fbar", "acoustic"),
    "SIW": ("siw", "substrate integrated"),
    "waveguide": ("waveguide",),
    "microstrip": ("microstrip",),
    "lumped L and C": ("lumped",),
}
OTHER = "other"
UNKNOWN = "not stated"
BASES = {"measured": "measured", "simulated": "simulated", "calculated": "calculated"}
SHAPES = {"measured": "circle", "simulated": "triangle-up", "calculated": "square"}
NAMES = {
    "center_frequency": "center frequency", "cutoff_frequency": "cutoff frequency", "bandwidth": "bandwidth",
    "fractional_bandwidth": "fractional bandwidth", "insertion_loss": "insertion loss", "return_loss": "return loss",
    "ripple": "ripple", "stopband_rejection": "stopband rejection", "isolation": "isolation",
    "common_mode_rejection": "common-mode rejection", "spurious_frequency": "spurious band",
    "transmission_zero": "transmission zero", "unloaded_q": "unloaded Q", "group_delay": "group delay",
}
# Only three hues stay apart for colour-blind readers in a scatter plot; the rest is grey and named in the tooltip.
HUES = {"light": ("#257de0", "#f47230", "#00b894", "#8a8a8a"), "dark": ("#338ced", "#e76624", "#00a888", "#8a8a8a")}
COLOURED = ("microstrip", "waveguide", "acoustic (BAW, FBAR)")


def family(facts: FilterFacts) -> str:
    text = f"{facts.realization.technology or ''} {facts.realization.layout or ''}".lower()
    if not text.strip():
        return UNKNOWN
    return next((name for name, words in FAMILIES.items() if any(w in text for w in words)), OTHER)


def _state(conditions: str) -> str:
    """'before tuning, minimum in passband' and 'before tuning' are one state of the device."""
    return conditions.split(",")[0].strip()


def bandwidth_and_loss(cards: Iterable[Card]) -> tuple[pd.DataFrame, list[str]]:
    """Points for loss against bandwidth and the ids of filters that have a loss without a bandwidth.
    Both numbers must come from the same source: the same measurement state or the same model."""
    rows, skipped = [], []
    for card in cards:
        facts, points = card.facts, []
        losses = facts.find("insertion_loss")
        for loss in losses:
            same = [r for r in facts.results if (r.basis, r.model, _state(r.conditions))
                    == (loss.basis, loss.model, _state(loss.conditions))]
            value = lambda quantity: next((r.value for r in same if r.quantity == quantity), None)
            centre = value("center_frequency") or next(
                (r.value for r in facts.requirements if r.quantity == "center_frequency"), None)
            ratio = value("fractional_bandwidth")
            if ratio is None and value("bandwidth") and centre:
                ratio = value("bandwidth") / centre
            if ratio:
                points.append({"filter": facts.name, "id": card.id, "technology": family(facts),
                               "bandwidth, %": ratio * 100, "loss, dB": loss.value, "data": BASES[loss.basis],
                               "f0, GHz": centre / 1e9 if centre else None, "conditions": loss.conditions or "—"})
        rows += points
        if losses and not points:
            skipped.append(card.id)
    return pd.DataFrame(rows), skipped


def families(cards: Iterable[Card]) -> pd.DataFrame:
    counts = Counter(family(c.facts) for c in cards)
    return pd.DataFrame([{"technology": k, "filters": n} for k, n in counts.most_common()])


def _band(facts: FilterFacts) -> tuple[float, float] | None:
    """Stated centre and bandwidth in Hz: the requirement, otherwise the first result."""
    values = [*facts.requirements, *facts.results]
    get = lambda quantity: next((v.value for v in values if v.quantity == quantity), None)
    centre, width, ratio = get("center_frequency"), get("bandwidth"), get("fractional_bandwidth")
    width = width or (ratio * centre if ratio and centre else None)
    return (centre, width) if centre and width else None


def response(facts: FilterFacts, points: int = 801) -> tuple[pd.DataFrame, tuple[float, float], str] | None:
    """Calculated |S21| in dB, the stated band edges in GHz and what it was calculated from.
    None if the card has not enough data."""
    band = _band(facts)
    edge = next((v.value for v in (*facts.results, *facts.requirements) if v.quantity == "cutoff_frequency"), None)
    if band:
        centre, width = band
        f = np.linspace(max(centre - 2 * width, centre / 100), centre + 2 * width, points)
    elif edge and facts.response in ("lowpass", "highpass") and facts.circuit.completeness == "full":
        f = np.linspace(edge / 100, 3 * edge, points)
        centre, width = (edge / 2, edge) if facts.response == "lowpass" else (2 * edge, 2 * edge)
    else:
        return None
    ports = {p.name: p for p in facts.ports}
    if facts.circuit.completeness == "full" and {"in", "out"} <= ports.keys():
        try:
            s, source = s21(facts, f), "circuit of the card, lossless"
            if not (ports["in"].ohm and ports["out"].ohm):
                source += "; the article states no port impedance, taken "
                source += " and ".join(f"{x:g}" for x in sorted({port_ohm(ports["in"]), port_ohm(ports["out"])})) + " Ω"
        except ValueError:  # an element or a port that the calculation does not know
            return None
    elif facts.couplings and facts.order:
        try:
            s, source = coupling_s(facts.couplings, facts.order, centre, width, f)[1], "coupling matrix, lossless"
        except ValueError:  # an unknown resonator name
            return None
    else:
        return None
    table = pd.DataFrame({"frequency, GHz": f / 1e9, "S21, dB": np.maximum(-loss_db(s), -80)})
    return table, ((centre - width / 2) / 1e9, (centre + width / 2) / 1e9), source


def touchstone(path: Path) -> pd.DataFrame:
    """S11 and S21 in dB from a two-port file written by scripts/simulate_hplane.py: hertz, dB and angle."""
    rows = [[float(x) for x in line.split()] for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and line[0] not in "!#"]
    return pd.concat([pd.DataFrame({"frequency, GHz": [r[0] / 1e9 for r in rows], "dB": [max(r[k], -80) for r in rows],
                                    "parameter": name}) for name, k in (("S11", 1), ("S21", 3))])


def simulation_chart(data: pd.DataFrame, theme: str = "light") -> alt.Chart:
    return alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("frequency, GHz:Q", title="Frequency, GHz", scale=alt.Scale(zero=False, nice=False)),
        y=alt.Y("dB:Q", title="S11 and S21, dB"),
        color=alt.Color("parameter:N", title=None, scale=alt.Scale(domain=["S11", "S21"], range=[HUES[theme][1], HUES[theme][0]])),
        strokeDash=alt.StrokeDash("parameter:N", title=None, scale=alt.Scale(domain=["S11", "S21"], range=[[5, 3], [1, 0]])),
        tooltip=["parameter", alt.Tooltip("frequency, GHz:Q", format=".4g"), alt.Tooltip("dB:Q", format=".2f")],
    ).properties(height=340)


def loss_chart(data: pd.DataFrame, theme: str = "light") -> alt.Chart:
    data = data.assign(colour=data["technology"].where(data["technology"].isin(COLOURED), "other technologies"))
    shown = [n for n in (*COLOURED, "other technologies") if n in set(data["colour"])]
    hue = dict(zip((*COLOURED, "other technologies"), HUES[theme]))
    return alt.Chart(data).mark_point(filled=True, size=110, opacity=0.9).encode(
        x=alt.X("bandwidth, %:Q", title="Fractional bandwidth, %", scale=alt.Scale(zero=True)),
        y=alt.Y("loss, dB:Q", title="Insertion loss, dB", scale=alt.Scale(zero=True)),
        color=alt.Color("colour:N", title="Technology", scale=alt.Scale(domain=shown, range=[hue[n] for n in shown])),
        shape=alt.Shape("data:N", title="Data", legend=alt.Legend(
            symbolFillColor="#8a8a8a", symbolStrokeColor="#8a8a8a"), scale=alt.Scale(
            domain=[b for b in SHAPES if b in set(data["data"])],
            range=[s for b, s in SHAPES.items() if b in set(data["data"])])),
        tooltip=["filter", "technology", alt.Tooltip("bandwidth, %:Q", format=".2f"),
                 alt.Tooltip("loss, dB:Q", format=".2f"), "data", "conditions",
                 alt.Tooltip("f0, GHz:Q", format=".4g"), "id"],
    ).properties(height=380)


def families_chart(data: pd.DataFrame, theme: str = "light") -> alt.LayerChart:
    base = alt.Chart(data).encode(
        x=alt.X("filters:Q", title="Filters", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("technology:N", title=None, sort="-x", axis=alt.Axis(labelLimit=220)),
        tooltip=["technology", "filters"])
    bars = base.mark_bar(color=HUES[theme][0], cornerRadiusEnd=4, size=18)
    return (bars + base.mark_text(align="left", dx=6, color="#8a8a8a").encode(text="filters:Q")).properties(
        height=40 * len(data) + 40)


def response_chart(data: pd.DataFrame, band: tuple[float, float], theme: str = "light") -> alt.LayerChart:
    x = alt.X("frequency, GHz:Q", title="Frequency, GHz", scale=alt.Scale(zero=False, nice=False))
    tips = [alt.Tooltip("frequency, GHz:Q", format=".4g"), alt.Tooltip("S21, dB:Q", format=".2f")]
    area = alt.Chart(pd.DataFrame({"from": [band[0]], "to": [band[1]]})).mark_rect(
        opacity=0.18, color="#8a8a8a").encode(x="from:Q", x2="to:Q")
    base = alt.Chart(data).encode(x=x)
    line = base.mark_line(color=HUES[theme][0], strokeWidth=2).encode(y=alt.Y("S21, dB:Q", title="S21, dB"))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["frequency, GHz"], empty=False, clear="pointerout")
    hover = base.mark_rule(color="#8a8a8a").encode(
        opacity=alt.condition(near, alt.value(0.8), alt.value(0)), tooltip=tips).add_params(near)
    return (area + line + hover).properties(height=340)
