"""Find filters by their parameters in the cards. The files are read each time: there are about a hundred of them."""
from collections.abc import Iterable
from dataclasses import dataclass

from .cards import Card
from .profiles.filter_charts import family

PREFERRED = ("measured", "simulated", "calculated")


@dataclass
class Found:
    card: Card
    frequency: float | None  # hertz: the centre of the band or the cutoff
    bandwidth: float | None  # ratio
    loss: float | None  # dB
    basis: str | None  # where the loss comes from


def summary(card: Card) -> Found:
    """The best supported value of every quantity: measured, then simulated, then calculated, then the requirement."""
    facts = card.facts
    results = sorted(facts.results, key=lambda r: PREFERRED.index(r.basis))
    values = [*results, *facts.requirements]
    get = lambda *names: next((v for v in values if v.quantity in names), None)
    number = lambda v: v.value if v else None
    centre, ratio, width = number(get("center_frequency")), number(get("fractional_bandwidth")), number(get("bandwidth"))
    if ratio is None and width and centre:
        ratio = width / centre
    loss = next((r for r in results if r.quantity == "insertion_loss"), None)
    return Found(card, centre or number(get("cutoff_frequency")), ratio, number(loss), loss.basis if loss else None)


def find(cards: Iterable[Card], *, response: str | None = None, technology: str | None = None,
         frequency: tuple[float, float] | None = None, bandwidth: tuple[float, float] | None = None,
         max_loss: float | None = None, order: int | None = None, circuit: bool = False) -> tuple[list[Found], int]:
    """Filters that meet all conditions, and how many more were left out only because a value is not in the card."""
    found, unknown = [], 0
    for card in cards:
        f, s = card.facts, summary(card)
        text = " ".join(filter(None, (f.realization.technology, f.realization.layout, family(f), f.name))).lower()
        if circuit and f.circuit.completeness != "full":
            continue
        checks = [f.response == response if f.response else None] if response else []
        if technology:
            checks.append(technology.lower() in text or (False if f.realization.technology else None))
        checks += [f.order == order if f.order else None] if order else []
        for value, limits in ((s.frequency, frequency), (s.bandwidth, bandwidth), (s.loss, max_loss and (0, max_loss))):
            if limits:
                checks.append(None if value is None else limits[0] <= value <= limits[1])
        if False in checks:
            continue
        if None in checks:
            unknown += 1
        else:
            found.append(s)
    return sorted(found, key=lambda s: (s.loss is None, s.loss or 0, s.card.id)), unknown
