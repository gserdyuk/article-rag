"""Charts of the filter profile: data taken from cards and Altair figures. No calls to Claude, no web page here."""
from collections import Counter
from collections.abc import Iterable

import altair as alt
import numpy as np
import pandas as pd

from ..cards import Card
from ..circuit import s21
from .filters import FilterFacts, coupling_s, loss_db

# The first word that occurs in the technology or layout decides. The order matters: "CPW" before "microstrip".
FAMILIES = {
    "копланарная линия": ("cpw", "coplanar"),
    "акустические (BAW, FBAR)": ("baw", "fbar", "acoustic"),
    "SIW": ("siw", "substrate integrated"),
    "волновод": ("waveguide",),
    "микрополосок": ("microstrip",),
    "сосредоточенные L и C": ("lumped",),
}
OTHER = "другое"
UNKNOWN = "не указано"
BASES = {"measured": "измерение", "simulated": "моделирование", "calculated": "расчёт"}
SHAPES = {"измерение": "circle", "моделирование": "triangle-up", "расчёт": "square"}
NAMES = {
    "center_frequency": "центральная частота", "cutoff_frequency": "частота среза", "bandwidth": "полоса",
    "fractional_bandwidth": "относительная полоса", "insertion_loss": "вносимые потери", "return_loss": "возвратные потери",
    "ripple": "неравномерность", "stopband_rejection": "подавление вне полосы", "isolation": "развязка",
    "common_mode_rejection": "подавление синфазного сигнала", "spurious_frequency": "паразитная полоса",
    "transmission_zero": "нуль передачи", "unloaded_q": "собственная добротность", "group_delay": "групповая задержка",
}
# Only three hues stay apart for colour-blind readers in a scatter plot; the rest is grey and named in the tooltip.
HUES = {"light": ("#257de0", "#f47230", "#00b894", "#8a8a8a"), "dark": ("#338ced", "#e76624", "#00a888", "#8a8a8a")}
COLOURED = ("микрополосок", "волновод", "акустические (BAW, FBAR)")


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
                points.append({"фильтр": facts.name, "номер": card.id, "технология": family(facts),
                               "полоса, %": ratio * 100, "потери, дБ": loss.value, "данные": BASES[loss.basis],
                               "f0, ГГц": centre / 1e9 if centre else None, "условия": loss.conditions or "—"})
        rows += points
        if losses and not points:
            skipped.append(card.id)
    return pd.DataFrame(rows), skipped


def families(cards: Iterable[Card]) -> pd.DataFrame:
    counts = Counter(family(c.facts) for c in cards)
    return pd.DataFrame([{"технология": k, "фильтров": n} for k, n in counts.most_common()])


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
    if not band:
        return None
    centre, width = band
    f = np.linspace(max(centre - 2 * width, centre / 100), centre + 2 * width, points)
    ports = {p.name: p for p in facts.ports}
    if facts.circuit.completeness == "full" and {"in", "out"} <= ports.keys():
        try:
            s, source = s21(facts, f), "схема из L, C и R, без потерь"
        except ValueError:  # an element or a port that the calculation does not know
            return None
    elif facts.couplings and facts.order:
        try:
            s, source = coupling_s(facts.couplings, facts.order, centre, width, f)[1], "матрица связи, без потерь"
        except ValueError:  # an unknown resonator name
            return None
    else:
        return None
    table = pd.DataFrame({"частота, ГГц": f / 1e9, "S21, дБ": np.maximum(-loss_db(s), -80)})
    return table, ((centre - width / 2) / 1e9, (centre + width / 2) / 1e9), source


def loss_chart(data: pd.DataFrame, theme: str = "light") -> alt.Chart:
    data = data.assign(цвет=data["технология"].where(data["технология"].isin(COLOURED), "остальные"))
    shown = [n for n in (*COLOURED, "остальные") if n in set(data["цвет"])]
    hue = dict(zip((*COLOURED, "остальные"), HUES[theme]))
    return alt.Chart(data).mark_point(filled=True, size=110, opacity=0.9).encode(
        x=alt.X("полоса, %:Q", title="Относительная полоса, %", scale=alt.Scale(zero=True)),
        y=alt.Y("потери, дБ:Q", title="Вносимые потери, дБ", scale=alt.Scale(zero=True)),
        color=alt.Color("цвет:N", title="Технология", scale=alt.Scale(domain=shown, range=[hue[n] for n in shown])),
        shape=alt.Shape("данные:N", title="Данные", legend=alt.Legend(
            symbolFillColor="#8a8a8a", symbolStrokeColor="#8a8a8a"), scale=alt.Scale(
            domain=[b for b in SHAPES if b in set(data["данные"])],
            range=[s for b, s in SHAPES.items() if b in set(data["данные"])])),
        tooltip=["фильтр", "технология", alt.Tooltip("полоса, %:Q", format=".2f"),
                 alt.Tooltip("потери, дБ:Q", format=".2f"), "данные", "условия",
                 alt.Tooltip("f0, ГГц:Q", format=".4g"), "номер"],
    ).properties(height=380)


def families_chart(data: pd.DataFrame, theme: str = "light") -> alt.LayerChart:
    base = alt.Chart(data).encode(
        x=alt.X("фильтров:Q", title="Фильтров", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("технология:N", title=None, sort="-x", axis=alt.Axis(labelLimit=220)),
        tooltip=["технология", "фильтров"])
    bars = base.mark_bar(color=HUES[theme][0], cornerRadiusEnd=4, size=18)
    return (bars + base.mark_text(align="left", dx=6, color="#8a8a8a").encode(text="фильтров:Q")).properties(
        height=40 * len(data) + 40)


def response_chart(data: pd.DataFrame, band: tuple[float, float], theme: str = "light") -> alt.LayerChart:
    x = alt.X("частота, ГГц:Q", title="Частота, ГГц", scale=alt.Scale(zero=False, nice=False))
    tips = [alt.Tooltip("частота, ГГц:Q", format=".4g"), alt.Tooltip("S21, дБ:Q", format=".2f")]
    area = alt.Chart(pd.DataFrame({"от": [band[0]], "до": [band[1]]})).mark_rect(
        opacity=0.18, color="#8a8a8a").encode(x="от:Q", x2="до:Q")
    base = alt.Chart(data).encode(x=x)
    line = base.mark_line(color=HUES[theme][0], strokeWidth=2).encode(y=alt.Y("S21, дБ:Q", title="S21, дБ"))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["частота, ГГц"], empty=False, clear="pointerout")
    hover = base.mark_rule(color="#8a8a8a").encode(
        opacity=alt.condition(near, alt.value(0.8), alt.value(0)), tooltip=tips).add_params(near)
    return (area + line + hover).properties(height=340)
