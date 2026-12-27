"""Charts of the filter profile: data taken from cards and Altair figures. No calls to Claude, no web page here."""
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import altair as alt
import numpy as np
import pandas as pd

from ..cards import Card
from ..circuit import LINES, port_ohm, s21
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


class Response(NamedTuple):
    data: pd.DataFrame  # columns `axis` and "S21, dB"
    bands: list[tuple[float, float]]  # pass bands in the units of the axis
    stated: bool  # the bands are from the article, otherwise from the calculated curve at -3 dB
    source: str
    axis: str
    unit: float  # hertz in one unit of the axis


def _scale(facts: FilterFacts) -> tuple[float, str]:
    """Hertz in one unit of the axis, and its name. Prototypes for 1 ohm have no real frequency."""
    lines = [e["f"] for e in facts.circuit.elements if e.kind in LINES and e.kind != "coupled_strips"]
    if lines and max(lines) <= 1:
        return lines[0], "f / f0"
    if all(p.ohm == 1 for p in facts.ports if p.name in ("in", "out")):
        return 1 / (2 * np.pi), "angular frequency of the prototype"
    return 1e9, "frequency, GHz"


def _found_bands(facts: FilterFacts) -> tuple[np.ndarray, list[tuple[float, float]]] | None:
    """Frequencies worth showing and the pass bands, found on the calculated curve: within 3 dB of its maximum."""
    parts = facts.circuit.elements
    lines = [e["f"] for e in parts if e.kind in LINES and e.kind != "coupled_strips"]
    if lines:  # the response repeats itself: one period is enough
        f = np.linspace(0.005, 1.995, 8001) * lines[0]
    else:
        coils, capacitors = ([abs(e[k]) for e in parts if e.kind == k] for k in "LC")
        if not (coils and capacitors):
            return None
        middle = 1 / (2 * np.pi * np.sqrt(np.median(coils) * np.median(capacitors)))
        f = np.geomspace(middle / 30, middle * 30, 12001)
    level = -loss_db(s21(facts, f))
    inside = level > level.max() - 3.0103
    if inside.all():
        return None
    starts = [k for k in np.flatnonzero(inside) if k == 0 or not inside[k - 1]]
    ends = [k for k in np.flatnonzero(inside) if k == len(f) - 1 or not inside[k + 1]]
    if facts.response == "lowpass" and inside[0]:  # it may pass again far above its band
        starts, ends = starts[:1], ends[:1]
    elif facts.response == "highpass" and inside[-1]:
        starts, ends = starts[-1:], ends[-1:]
    edges = [f[k] for k in (*starts, *ends) if 0 < k < len(f) - 1]
    low, high = min(edges), max(edges)
    if starts[0] == 0 and ends[-1] == len(f) - 1:  # a stop band
        show = max(low - 2 * (high - low), low / 100), high + 2 * (high - low)
    elif starts[0] == 0:
        show = high / 100, 3 * high
    elif ends[-1] == len(f) - 1:
        show = low / 100, 3 * low
    else:
        show = max(low - 1.5 * (high - low), low / 100), high + 1.5 * (high - low)
    if lines:
        show = max(show[0], f[0]), min(show[1], f[-1])
    bands = [(0.0 if a == 0 else max(f[a], show[0]), min(f[b], show[1])) for a, b in zip(starts, ends)]
    return show, bands


def response(facts: FilterFacts, points: int = 801) -> Response | None:
    """Calculated |S21| around the pass band. None if the card has not enough data."""
    ports = {p.name: p for p in facts.ports}
    whole = facts.circuit.completeness == "full" and {"in", "out"} <= ports.keys()
    if not whole and not (facts.couplings and facts.order):
        return None
    try:
        band = _band(facts)
        edge = next((v.value for v in (*facts.results, *facts.requirements) if v.quantity == "cutoff_frequency"), None)
        unit, axis = _scale(facts) if whole else (1e9, "frequency, GHz")
        if band and unit == 1e9 and not (whole and facts.response == "multiband"):  # one stated band does not describe two
            centre, width = band
            show, bands = (max(centre - 2 * width, centre / 100), centre + 2 * width), [(centre - width / 2, centre + width / 2)]
        elif edge and unit == 1e9 and facts.response == "lowpass":
            show, bands = (edge / 100, 3 * edge), [(0, edge)]
        elif edge and unit == 1e9 and facts.response == "highpass":
            show, bands = (edge / 100, 3 * edge), [(edge, 3 * edge)]
        elif whole and (found := _found_bands(facts)):
            show, bands = found
            band = edge = None
        else:
            return None
        f = np.linspace(*show, points)
        if whole:
            s, source = s21(facts, f), "circuit of the card, lossless"
            if not (ports["in"].ohm and ports["out"].ohm):
                source += "; the article states no port impedance, taken "
                source += " and ".join(f"{x:g}" for x in sorted({port_ohm(ports["in"]), port_ohm(ports["out"])})) + " Ω"
        else:
            s, source = coupling_s(facts.couplings, facts.order, centre, width, f)[1], "coupling matrix, lossless"
    except ValueError:  # an element, a port or a resonator name that the calculation does not know
        return None
    table = pd.DataFrame({axis: f / unit, "S21, dB": np.maximum(-loss_db(s), -80)})
    return Response(table, [(a / unit, b / unit) for a, b in bands], bool(band or edge), source, axis, unit)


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


def response_chart(r: Response, theme: str = "light") -> alt.LayerChart:
    x = alt.X(f"{r.axis}:Q", title=r.axis[0].upper() + r.axis[1:] if len(r.axis) > 6 else r.axis, scale=alt.Scale(zero=False, nice=False))
    tips = [alt.Tooltip(f"{r.axis}:Q", format=".4g"), alt.Tooltip("S21, dB:Q", format=".2f")]
    area = alt.Chart(pd.DataFrame(r.bands, columns=["from", "to"])).mark_rect(
        opacity=0.18, color="#8a8a8a").encode(x="from:Q", x2="to:Q")
    base = alt.Chart(r.data).encode(x=x)
    line = base.mark_line(color=HUES[theme][0], strokeWidth=2).encode(y=alt.Y("S21, dB:Q", title="S21, dB"))
    near = alt.selection_point(nearest=True, on="pointerover", fields=[r.axis], empty=False, clear="pointerout")
    hover = base.mark_rule(color="#8a8a8a").encode(
        opacity=alt.condition(near, alt.value(0.8), alt.value(0)), tooltip=tips).add_params(near)
    return (area + line + hover).properties(height=340)
