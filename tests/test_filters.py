import numpy as np
import pytest
from pydantic import ValidationError

from article_rag.metrics import field_scores, precision_at_k, recall_at_k
from article_rag.profiles.filters import Branch, FilterFacts, ladder_s21, loss_db

W1 = 1 / (2 * np.pi)  # 1 rad/s in Hz


def ladder(g, r0=1.0, w0=1.0):
    return [
        Branch(place="shunt", kind="C", value=x / (r0 * w0)) if i % 2 == 0
        else Branch(place="series", kind="L", value=x * r0 / w0)
        for i, x in enumerate(g)
    ]


def test_butterworth_3_against_closed_form():
    w = np.array([0.3, 1.0, 2.0, 5.0])
    got = loss_db(ladder_s21(ladder([1, 2, 1]), w * W1, 1, 1))
    assert np.allclose(got, 10 * np.log10(1 + w**6))


def test_chebyshev_5_table_values():
    el = ladder([2.1349, 1.0911, 3.0009, 1.0911, 2.1349])
    w = np.array([0.5, 1.0, 2.0])
    t5 = 16 * w**5 - 20 * w**3 + 5 * w
    want = 10 * np.log10(1 + (10**0.1 - 1) * t5**2)
    assert np.allclose(loss_db(ladder_s21(el, w * W1, 1, 1)), want, atol=0.01)


def test_scaling_to_50_ohm_1_ghz():
    el = ladder([1, 2, 1], 50, 2 * np.pi * 1e9)
    assert el[0].value == pytest.approx(3.183e-12, rel=1e-3)
    assert loss_db(ladder_s21(el, 1e9))[0] == pytest.approx(3.0103, abs=1e-3)


def test_finite_q_adds_loss():
    el, f = ladder([1, 2, 1]), 0.5 * W1
    assert loss_db(ladder_s21(el, f, 1, 1, q_l=40))[0] > loss_db(ladder_s21(el, f, 1, 1))[0]


def test_coupling_matrix_gives_the_stated_return_loss():
    from article_rag.profiles.filters import Coupling, coupling_s
    m = {"S1": 1.0137, "12": 0.8653, "23": 0.6357, "34": 0.6357, "45": 0.8653, "5L": 1.0137}  # arXiv 1909.00723, 20 dB
    f = np.linspace(3.6205e9, 3.7405e9, 2001)
    s11, s21 = coupling_s([Coupling(a=k[0], b=k[1], value=v) for k, v in m.items()], 5, 3.68e9, 120e6, f)
    assert np.allclose(abs(s11) ** 2 + abs(s21) ** 2, 1)
    assert loss_db(s11).min() == pytest.approx(20, abs=0.1)


def test_card_rejects_nonsense():
    with pytest.raises(ValidationError):
        FilterFacts(name="x", order=0)


def test_metrics():
    assert recall_at_k(["a", "b", "c"], {"a", "z"}, 2) == 0.5
    assert precision_at_k(["a", "b", "c"], {"a", "z"}, 2) == 0.5
    truth = {"order": 5, "f0_hz": 1e9, "fbw": None, "technology": "Hairpin", "unloaded_q": 120}
    pred = {"order": 4, "f0_hz": 1.01e9, "fbw": 0.05, "technology": "hairpin"}
    assert field_scores(pred, truth) == {
        "order": "wrong", "f0_hz": "correct", "fbw": "invented",
        "technology": "correct", "unloaded_q": "missed",
    }


def test_size_with_wrong_unit_or_invented_is_reported():
    from article_rag.device import Dimension, Realization
    from article_rag.profiles.filters import missing_dimensions

    size = lambda symbol, value, page=1: Dimension(symbol=symbol, kind="line_width", where="line", value=value, page=page)
    pages = ["W1 = 1.52 mm, S1 = 20 mil, l1 = 0, ls1 = \u22120.439", "nothing here"]
    good = [size("W1", 1.52e-3), size("S1", 508e-6), size("d", 0), size("d", -0.439e-3)]
    bad = [size("W1", 1.53e-3), size("W1", 1.52e-3, page=2), size("W1", 1.52e-3, page=9), size("W1", 1.52e-4)]
    facts = FilterFacts(name="x", realization=Realization(dimensions=good + bad))
    assert missing_dimensions(facts, pages) == bad


def test_response_says_that_the_port_impedance_is_assumed():
    from article_rag.device import Circuit, Element, Param, Port
    from article_rag.profiles.filter_charts import response
    from article_rag.profiles.filters import FilterFacts, FilterResult
    coil = Element(name="L1", kind="L", nodes=["a", "b"], params=[Param(name="L", value=1e-9)])
    facts = FilterFacts(name="x", circuit=Circuit(completeness="full", elements=[coil]),
                        ports=[Port(name="in", node="a"), Port(name="out", node="b")],
                        results=[FilterResult(quantity=q, value=v, unit="Hz", basis="simulated")
                                 for q, v in (("center_frequency", 2e9), ("bandwidth", 1e8))])
    assert response(facts).source.endswith("taken 50 Ω")
    for p in facts.ports:
        p.ohm = 75
    assert "taken" not in response(facts).source


def test_low_pass_response_is_drawn_from_its_cutoff():
    from article_rag.device import Circuit, Element, Param, Port
    from article_rag.profiles.filter_charts import response
    from article_rag.profiles.filters import FilterFacts, FilterResult
    parts = [Element(name="C1", kind="C", nodes=["a", "0"], params=[Param(name="C", value=1 / (np.pi * 50 * 1e9))]),
             Element(name="R1", kind="R", nodes=["a", "b"], params=[Param(name="R", value=1e-6)])]
    facts = FilterFacts(name="x", response="lowpass", circuit=Circuit(completeness="full", elements=parts),
                        ports=[Port(name="in", node="a"), Port(name="out", node="b")],
                        results=[FilterResult(quantity="cutoff_frequency", value=1e9, unit="Hz", basis="calculated")])
    data, bands, stated, *_ = response(facts)
    assert stated and bands == [(0, 1)] and data["frequency, GHz"].max() == 3
    assert np.interp(1, data["frequency, GHz"], data["S21, dB"]) == pytest.approx(-3.01, abs=0.01)


def test_bands_are_found_on_the_curve_when_they_are_not_stated():
    from article_rag.device import Circuit, Element, Param, Port
    from article_rag.profiles.filter_charts import response
    from article_rag.profiles.filters import FilterFacts

    def circuit(ohm, *parts):
        elements = [Element(name=f"{kind}{n}", kind=kind, nodes=nodes, params=[Param(name=kind, value=v)])
                    for n, (kind, nodes, v) in enumerate(parts)]
        return response(FilterFacts(name="x", circuit=Circuit(completeness="full", elements=elements),
                                    ports=[Port(name="in", node="a", ohm=ohm), Port(name="out", node="b", ohm=ohm)]))
    low = circuit(1, ("C", ["a", "0"], 1), ("L", ["a", "b"], 2), ("C", ["b", "0"], 1))  # Butterworth, 1 rad/s
    assert low.axis.startswith("angular") and not low.stated and low.bands[0] == pytest.approx((0, 1), abs=2e-3)
    high = circuit(1, ("L", ["a", "0"], 1), ("C", ["a", "b"], 0.5), ("L", ["b", "0"], 1))
    assert high.bands[0] == pytest.approx((1, 3), abs=2e-3)
    q = 20  # a series resonator between 1 ohm ports: 3 dB bandwidth is 1 / q
    band = circuit(1, ("L", ["a", "m"], 2 * q), ("C", ["m", "b"], 1 / (2 * q)))
    a, b = band.bands[0]
    assert b - a == pytest.approx(1 / q, rel=0.03) and a * b == pytest.approx(1, abs=2e-3)
    stop = circuit(1, ("L", ["a", "b"], 1 / q), ("C", ["a", "b"], q))
    assert len(stop.bands) == 2 and stop.bands[0][0] == 0
