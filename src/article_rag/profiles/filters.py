"""Filter profile: what to extract from an article, and how to check it by calculation."""
import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field


class Element(BaseModel):
    name: str | None = Field(None, description="designator in the article, e.g. L1")
    place: Literal["series", "shunt", "other"] = Field(
        description="position in a ladder from source to load; 'other' if it is not a simple ladder branch"
    )
    kind: Literal["L", "C"]
    value: float = Field(gt=0, description="henry or farad")


class Dimension(BaseModel):
    """One size of the physical filter. A list fits any structure: hairpin, waveguide, BAW stack."""

    symbol: str = Field(description="as in the article, e.g. W1; a short name if it has no symbol")
    kind: Literal[
        "line_width", "gap", "line_length", "tap_position", "via_diameter", "via_pitch", "cavity_size",
        "iris_or_window", "post_or_screw", "substrate_height", "metal_thickness", "layer_thickness",
        "overall_size", "other",
    ]
    where: str = Field(description="what it belongs to, e.g. 'resonator 1', 'between resonators 2 and 3'")
    value: float = Field(gt=0, description="metres")
    page: int = Field(ge=1, description="page where the value is stated")


class Material(BaseModel):
    role: Literal["substrate", "conductor", "dielectric_resonator", "piezoelectric", "other"]
    name: str = Field(description="e.g. Rogers RO3003, FR4, Nb, air")
    er: float | None = Field(None, ge=1, description="relative permittivity")
    tan_d: float | None = Field(None, ge=0, description="loss tangent")


class Evidence(BaseModel):
    field: str = Field(description="name of the card field this supports")
    page: int = Field(ge=1)
    quote: str = Field(description="short verbatim fragment of the article text, up to 15 words")


class Statement(BaseModel):
    value: str = Field(description="as written, with the unit")
    page: int = Field(ge=1)
    quote: str = Field(description="short verbatim fragment, up to 15 words")


class Discrepancy(BaseModel):
    """The article gives different values of one quantity for the same filter and the same basis."""

    field: str
    statements: list[Statement] = Field(description="two or more")
    used: str = Field(description="the value put into the card")
    reason: str = Field(description="why this value, one short sentence")


class FilterFacts(BaseModel):
    """What the LLM extracts for one filter. None means 'not stated': never guess a value."""

    name: str = Field(description="short label that tells this filter from others in the article")
    basis: Literal["measured", "simulated", "calculated"] = Field(description="where the numbers come from")
    response: Literal["lowpass", "highpass", "bandpass", "bandstop"] | None = None
    order: int | None = Field(None, ge=1)
    technology: str | None = Field(None, description="e.g. microstrip, SIW, lumped LC, FBAR, CPW")
    f0_hz: float | None = Field(None, gt=0, description="center or cutoff frequency, Hz")
    fbw: float | None = Field(None, gt=0, description="fractional bandwidth, 0.05 = 5%")
    insertion_loss_db: float | None = Field(None, ge=0, description="positive number, dB")
    return_loss_db: float | None = Field(None, ge=0, description="positive number, dB")
    unloaded_q: float | None = Field(None, gt=0)
    source_ohm: float | None = Field(None, gt=0)
    load_ohm: float | None = Field(None, gt=0)
    elements: list[Element] = Field(default_factory=list, description="lumped L and C values, if listed")
    topology: str | None = Field(None, description="e.g. hairpin, interdigital, combline, open-loop, iris-coupled")
    dimensions: list[Dimension] = Field(default_factory=list, description="sizes of the final design, if listed")
    materials: list[Material] = Field(default_factory=list)
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    evidence: list[Evidence] = Field(description="one entry for every field that is not None")


class ArticleFacts(BaseModel):
    filters: list[FilterFacts]


INSTRUCTIONS = """Extract the filters that this article itself designs, simulates or measures.
Skip filters of other authors, such as rows of comparison tables.
Make a separate entry for each filter, and for measured and simulated results of the same filter.
Fill a field only if the article states the value, or gives it by plain arithmetic on stated values
(fractional bandwidth from bandwidth and center frequency). Otherwise leave it null: a missing value
is fine, an invented one is not. Convert to the units in the schema.
For every filled field add evidence: the page and a short verbatim quote copied exactly from the text.
For a list (elements, dimensions, materials) one quote per table or sentence is enough.
Dimensions: take the final design, not the starting values or parameter sweeps. Copy every listed size
and convert it to metres (1 mil = 25.4e-6 m). If the unit is not stated, leave the size out.
If the article gives different values of one quantity for this filter, or a stated value does not follow
from the other stated values, record it in discrepancies and say which value you used. Different values
from measurement, simulation and calculation are not a discrepancy, and neither is rounding.
The text comes from a PDF: figures are missing and tables may be broken. Leave out what is unreadable."""


METRES = {"mm": 1e-3, "um": 1e-6, "nm": 1e-9, "cm": 1e-2, "mil": 25.4e-6, "inch": 25.4e-3, "m": 1.0}


def missing_dimensions(facts: FilterFacts, pages: list[str]) -> list[Dimension]:
    """Sizes whose number is not on the claimed page in any unit: a wrong conversion or an invention.
    A size that passes can still belong to another symbol."""
    out = []
    for d in facts.dimensions:
        text = pages[d.page - 1] if d.page <= len(pages) else ""
        numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?|\.\d+", text)]
        if not any(abs(n * unit - d.value) <= 1e-6 * d.value for n in numbers for unit in METRES.values()):
            out.append(d)
    return out


def ladder_s21(elements, freq_hz, rs=50.0, rl=50.0, q_l=np.inf, q_c=np.inf) -> np.ndarray:
    """S21 of an LC ladder as a product of ABCD matrices. Q is taken constant over frequency."""
    w = 2 * np.pi * np.atleast_1d(np.asarray(freq_hz, float))
    if np.any(w <= 0):
        raise ValueError("frequency must be positive")
    if any(e.place == "other" for e in elements):
        raise ValueError("not a simple ladder")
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


def loss_db(s21) -> np.ndarray:
    return -20 * np.log10(np.abs(s21))
