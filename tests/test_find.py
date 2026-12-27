from article_rag import cards
from article_rag.find import find, summary
from article_rag.profiles.filters import ArticleFacts, FilterFacts, FilterResult

UNITS = {"center_frequency": "Hz", "bandwidth": "Hz", "insertion_loss": "dB"}


def card(name, technology="microstrip", basis="measured", **values):
    results = [FilterResult(quantity=k, value=v, unit=UNITS[k], basis=basis) for k, v in values.items()]
    facts = FilterFacts(name=name, response="bandpass", order=3, results=results, realization={"technology": technology})
    return cards.from_article(f"arxiv:{name}", ArticleFacts(filters=[facts]), "m")[0]


def names(result):
    return [s.card.facts.name for s in result[0]], result[1]


def test_conditions_hold_together_and_unknown_values_are_counted():
    all_ = [card("a", center_frequency=2e9, bandwidth=1e8, insertion_loss=2), card("b", center_frequency=2.1e9, insertion_loss=1),
            card("c", center_frequency=9e9, insertion_loss=0.1), card("d", insertion_loss=0.2), card("e", "waveguide", center_frequency=2e9)]
    assert names(find(all_, frequency=(1e9, 3e9))) == (["b", "a", "e"], 1)  # the least loss first, d has no frequency
    assert names(find(all_, technology="Microstrip", frequency=(1e9, 3e9), max_loss=1.5)) == (["b"], 1)
    assert names(find(all_, bandwidth=(0.04, 0.06))) == (["a"], 4)
    assert names(find(all_, order=4)) == ([], 0) and names(find(all_, circuit=True)) == ([], 0)


def test_measured_value_is_preferred():
    c = card("a", basis="simulated", center_frequency=2e9, insertion_loss=1)
    c.facts.results.append(FilterResult(quantity="insertion_loss", value=3, unit="dB", basis="measured"))
    s = summary(c)
    assert (s.loss, s.basis, s.frequency) == (3, "measured", 2e9)
