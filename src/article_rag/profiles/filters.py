"""Filter profile: what a filter card adds to the root, what to extract, how to check it by calculation."""
import re
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from pydantic import Field

from ..device import Block, DeviceFacts, Dimension, Requirement, Result

QUANTITIES = {
    "center_frequency": "Hz", "cutoff_frequency": "Hz", "bandwidth": "Hz", "fractional_bandwidth": "1",
    "insertion_loss": "dB", "return_loss": "dB", "ripple": "dB", "stopband_rejection": "dB",
    "isolation": "dB", "common_mode_rejection": "dB", "spurious_frequency": "Hz", "transmission_zero": "Hz",
    "unloaded_q": "1", "group_delay": "s",
}
Quantity = Literal[
    "center_frequency", "cutoff_frequency", "bandwidth", "fractional_bandwidth", "insertion_loss", "return_loss",
    "ripple", "stopband_rejection", "isolation", "common_mode_rejection", "spurious_frequency", "transmission_zero",
    "unloaded_q", "group_delay",
]


class FilterRequirement(Requirement):
    quantity: Quantity


class FilterResult(Result):
    quantity: Quantity


class Coupling(Block):
    """One non-zero entry of the normalized coupling matrix; the matrix is symmetric."""

    a: str = Field(description="S, L or the number of a resonator")
    b: str = Field(description="S, L or the number of a resonator; the same as `a` for a detuned resonator")
    value: float


class FilterFacts(DeviceFacts):
    KIND: ClassVar[str] = "filter"
    QUANTITIES: ClassVar[dict[str, str]] = QUANTITIES

    response: Literal["lowpass", "highpass", "bandpass", "bandstop", "multiband"] | None = None
    order: int | None = Field(None, ge=1)
    couplings: list[Coupling] = Field(default_factory=list, description="normalized coupling matrix, if stated")
    requirements: list[FilterRequirement] = Field(default_factory=list)
    results: list[FilterResult] = Field(default_factory=list)


class ArticleFacts(Block):
    filters: list[FilterFacts]


INSTRUCTIONS = """Extract the filters that this article itself designs, simulates or measures.
Skip filters of other authors, such as rows of comparison tables.
One entry is one filter. Its measurement and all its simulations go into `results` of that entry.
Another substrate, frequency, topology or scale is another filter; an ideal circuit and the layout
that realizes it are two entries.
Fill a field only if the article states the value, or gives it by plain arithmetic on stated values
(fractional bandwidth from bandwidth and center frequency). Otherwise leave it null or empty: a missing
value is fine, an invented one is not.
Values: use these units: """ + ", ".join(f"{q} {u}" for q, u in QUANTITIES.items()) + """
(1 means a plain ratio: 5% is 0.05). Loss, return loss and rejection are positive numbers. Say in
`relation` if the article gives a limit and not a value. A design goal or a mask is a requirement,
an achieved value is a result. Name the band in `conditions` if there are several.
Every result has its own evidence: the page and a short verbatim quote copied exactly from the text.
Every other filled field has an entry in `evidence`; for elements, dimensions and materials one quote
per table or sentence is enough.
Ports: call them in and out if the article gives no names.
Circuit: ideal elements only, as a list of connections. Name the nodes yourself, ground is '0'. A series
element joins two nodes, a shunt element joins a node and '0'. Units are henry, farad and ohm. Mark it
full only if every element, connection and value is stated. Figures are missing from the text, so leave
the circuit empty with completeness none if the connections are not clear.
Couplings: copy the normalized coupling matrix if its numbers are stated, each pair once. S is the source,
L is the load. "M12 = M45 = 0.87" is two entries.
Dimensions: take the final design, not the starting values or parameter sweeps. Copy every listed size
and convert it to metres (1 mil = 25.4e-6 m). Zero and negative offsets are sizes too: keep them. If the unit is not stated, leave the size out.
If the article gives different values of one quantity for this filter, or a stated value does not follow
from the other stated values, record it in discrepancies and say which value you used. Different values
from measurement, simulation and calculation are not a discrepancy, and neither is rounding.
The text comes from a PDF: figures are missing and tables may be broken. Leave out what is unreadable."""


METRES = {"mm": 1e-3, "um": 1e-6, "nm": 1e-9, "cm": 1e-2, "mil": 25.4e-6, "inch": 25.4e-3, "m": 1.0}


def missing_dimensions(facts: FilterFacts, pages: list[str]) -> list[Dimension]:
    """Sizes whose number is not on the claimed page in any unit: a wrong conversion or an invention.
    A size that passes can still belong to another symbol."""
    out = []
    for d in facts.realization.dimensions:
        text = pages[d.page - 1] if d.page <= len(pages) else ""
        numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?|\.\d+", text)]
        if not any(abs(n * unit - abs(d.value)) <= 1e-6 * abs(d.value) for n in numbers for unit in METRES.values()):
            out.append(d)
    return out


@dataclass
class Branch:
    """One branch of an LC ladder, from source to load."""

    place: Literal["series", "shunt"]
    kind: Literal["L", "C"]
    value: float  # henry or farad


def ladder_s21(elements, freq_hz, rs=50.0, rl=50.0, q_l=np.inf, q_c=np.inf) -> np.ndarray:
    """S21 of an LC ladder as a product of ABCD matrices. Q is taken constant over frequency."""
    w = 2 * np.pi * np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(w <= 0):
        raise ValueError("frequency must be positive")
    m = np.broadcast_to(np.eye(2, dtype=complex), (w.size, 2, 2))
    for e in elements:
        z = w * e.value * (1j + 1 / q_l) if e.kind == "L" else (1 / q_c - 1j) / (w * e.value)
        link = np.zeros((w.size, 2, 2), complex)
        link[:, 0, 0] = link[:, 1, 1] = 1
        if e.place == "series":
            link[:, 0, 1] = z
        else:
            link[:, 1, 0] = 1 / z
        m = m @ link
    a, b, c, d = m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1]
    return 2 * np.sqrt(rs * rl) / (a * rl + b + c * rs * rl + d * rs)


def coupling_s(couplings: list[Coupling], order: int, f0: float, bandwidth: float, freq_hz) -> tuple[np.ndarray, np.ndarray]:
    """(S11, S21) of a lossless bandpass filter from its normalized coupling matrix. Narrowband model."""
    names = ["S", *map(str, range(1, order + 1)), "L"]
    m = np.zeros((order + 2, order + 2), complex)
    for c in couplings:
        i, j = names.index(c.a), names.index(c.b)
        m[i, j] = m[j, i] = c.value
    f = np.atleast_1d(np.asarray(freq_hz, float))
    ends, inside = np.zeros(order + 2), np.ones(order + 2)
    ends[[0, -1]], inside[[0, -1]] = 1, 0
    lowpass = f0 / bandwidth * (f / f0 - f0 / f)
    inverse = np.linalg.inv(m - 1j * np.diag(ends) + lowpass[:, None, None] * np.diag(inside))
    return 1 + 2j * inverse[:, 0, 0], -2j * inverse[:, -1, 0]


def loss_db(s21) -> np.ndarray:
    return -20 * np.log10(np.abs(s21))
