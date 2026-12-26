"""Root of every device card: what does not depend on the kind of device. One card is one device,
its measurement and simulations are entries in `results`.

Blocks: passport and origin (cards.py), ports, circuit, realization, requirements, models, results, evidence.
Kinds of devices (profiles/) add their class fields and the list of their quantities. Calculation and
the circuit generator read only this root. All values are in SI units; dB, dBm and % free ratios are as named."""
from collections import Counter
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


def _all_required(schema: dict) -> None:
    """For the LLM every field is required and may be null: an optional field can get lost silently."""
    schema["required"] = list(schema.get("properties", {}))


class Block(BaseModel):
    model_config = ConfigDict(json_schema_extra=_all_required, extra="forbid")


class Quote(Block):
    page: int = Field(ge=1)
    quote: str = Field(description="short verbatim fragment of the article text, up to 15 words")


class Evidence(Quote):
    field: str = Field(description="name of the field this supports; for a list one entry per table is enough")


class Port(Block):
    name: str = Field(description="e.g. in, out, common, Vtune")
    role: Literal["signal", "supply", "control", "local_oscillator", "other"] = "signal"
    ohm: float | None = Field(None, gt=0, description="real reference impedance, if stated")
    balanced: bool | None = Field(None, description="true for a differential port, null if not stated")
    node: str | None = Field(None, description="circuit node, null if no circuit is given")
    node_minus: str = Field("0", description="return node; '0' is ground")


# kind -> number of nodes, required parameters (SI units, angles in degrees)
ELEMENTS: dict[str, tuple[int | None, tuple[str, ...]]] = {
    "L": (2, ("L",)), "C": (2, ("C",)), "R": (2, ("R",)),
    "transformer": (4, ("n",)),  # primary +, -, secondary +, -; n = V1 / V2
    "line": (2, ("z0", "deg", "f")),  # electrical length in degrees at frequency f
    "open_stub": (1, ("z0", "deg", "f")), "short_stub": (1, ("z0", "deg", "f")),
    "coupled_lines": (4, ("z0e", "z0o", "deg", "f")),  # line A start, end, line B start, end; optional deg_o
    # any number of strips side by side: start and end of strip 1, of strip 2, ...; F/m with and without the dielectric
    "coupled_strips": (None, ("length",)),  # and c11, c12, c22, ..., air11, air12, air22, ...
    "block": (None, ()),  # another circuit, see `ref`
    "other": (None, ()),
}


class Param(Block):
    name: str = Field(description="L (henry), C (farad), R (ohm), n, z0, z0e, z0o (ohm), deg (at f), "
                                  "deg_o (at f, only if the odd mode of coupled lines has another length), f (hertz)")
    value: float


class Element(Block):
    name: str = Field(description="designator in the article, e.g. L1")
    kind: Literal["L", "C", "R", "transformer", "line", "open_stub", "short_stub", "coupled_lines", "coupled_strips",
                  "block", "other"] = Field(description="coupled_strips is filled in by a program only")
    nodes: list[str] = Field(description="node names in the order fixed for this kind; '0' is ground")
    params: list[Param] = Field(default_factory=list)
    ref: str | None = Field(None, description="for a block: name of a circuit in `blocks` or id of another card")

    def __getitem__(self, name: str) -> float:
        return next(p.value for p in self.params if p.name == name)


class Circuit(Block):
    """An ideal circuit. Losses and parasitics belong to models, not here."""

    name: str = "main"
    completeness: Literal["full", "partial", "none"] = Field(
        "none", description="full: every element, node and value is known, so the circuit can be calculated")
    pins: list[str] = Field(default_factory=list, description="for a block: its nodes that are visible outside")
    elements: list[Element] = Field(default_factory=list)


class Dimension(Block):
    """One size of the physical device. A list fits any structure: hairpin, waveguide, BAW stack."""

    symbol: str = Field(description="as in the article, e.g. W1; a short name if it has no symbol")
    kind: Literal[
        "line_width", "gap", "line_length", "tap_position", "via_diameter", "via_pitch", "cavity_size",
        "iris_or_window", "post_or_screw", "substrate_height", "metal_thickness", "layer_thickness",
        "overall_size", "other",
    ]
    where: str = Field(description="what it belongs to, e.g. 'resonator 1', 'between resonators 2 and 3'")
    value: float = Field(description="metres; an offset may be zero or negative, keep its sign")
    page: int = Field(ge=1, description="page where the value is stated")


class Material(Block):
    role: Literal["substrate", "conductor", "dielectric_resonator", "piezoelectric", "semiconductor", "other"]
    name: str = Field(description="e.g. Rogers RO3003, FR4, Nb, air")
    er: float | None = Field(None, ge=1, description="relative permittivity")
    tan_d: float | None = Field(None, ge=0, description="loss tangent")


class Realization(Block):
    technology: str | None = Field(None, description="e.g. microstrip, SIW, lumped LC, FBAR, CPW, GaAs MMIC")
    layout: str | None = Field(None, description="physical arrangement, e.g. hairpin, interdigital, iris-coupled")
    materials: list[Material] = Field(default_factory=list)
    dimensions: list[Dimension] = Field(default_factory=list, description="sizes of the final design, if listed")


class Value(Block):
    quantity: str
    value: float
    unit: str = Field(description="the unit fixed for this quantity")
    relation: Literal["=", ">=", "<=", "~"] = Field("=", description="'greater than 9 dB' is >=, 'about' is ~")
    f_from: float | None = Field(None, gt=0, description="Hz; where the value holds. One frequency: f_from = f_to")
    f_to: float | None = Field(None, gt=0, description="Hz")
    ports: str = Field("", description="port names for a value between ports, e.g. 'in-out'; empty if obvious")
    conditions: str = Field("", description="temperature, bias, input power, tuning state, band number; empty if none")


class Requirement(Value):
    """What the device had to do: a specification or a mask, not an achieved value."""


class Model(Block):
    """How a calculated or simulated result was obtained."""

    name: str = Field(description="short label used in results, e.g. ADS, HFSS, ideal circuit")
    analysis: Literal["dc", "ac", "transient", "harmonic_balance", "electromagnetic", "other"]
    tool: str | None = None
    includes: str = Field("", description="losses, parasitics and other effects taken into account, if stated")
    limits: str = Field("", description="what the model neglects or where it stops being valid, if stated")


class Result(Value):
    basis: Literal["measured", "simulated", "calculated"] = Field(description="where the number comes from")
    model: str | None = Field(None, description="name from `models`; null for a measurement")
    evidence: list[Quote] = Field(default_factory=list)


class Statement(Quote):
    value: str = Field(description="as written, with the unit")


class Discrepancy(Block):
    """The article gives different values of one quantity for the same device and the same basis."""

    field: str
    statements: list[Statement] = Field(description="two or more")
    used: str = Field(description="the value put into the card")
    reason: str = Field(description="why this value, one short sentence")


class DeviceFacts(Block):
    """What a person or the LLM fills in. None or an empty list means 'not stated': never guess a value."""

    KIND: ClassVar[str] = ""
    QUANTITIES: ClassVar[dict[str, str]] = {}  # quantity -> unit

    name: str = Field(description="short label that tells this device from others in the source")
    purpose: str | None = Field(None, description="what it is for, a few words, if stated")
    ports: list[Port] = Field(default_factory=list)
    circuit: Circuit = Field(default_factory=Circuit)
    blocks: list[Circuit] = Field(default_factory=list, description="circuits used as elements of other circuits")
    realization: Realization = Field(default_factory=Realization)
    requirements: list[Requirement] = Field(default_factory=list)
    models: list[Model] = Field(default_factory=list)
    results: list[Result] = Field(default_factory=list)
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list, description="for every filled field outside results")

    def find(self, quantity: str, basis: str | None = None) -> list[Result]:
        return [r for r in self.results if r.quantity == quantity and basis in (None, r.basis)]


def problems(facts: DeviceFacts) -> list[str]:
    """Mechanical check of a filled card. It reports and does not raise: an extraction that costs money
    must not be lost because of one bad element."""
    out = []
    blocks = {b.name: b for b in facts.blocks}
    for circuit in (facts.circuit, *facts.blocks):
        where, names = circuit.name, Counter(e.name for e in circuit.elements)
        out += [f"{where}: {n} elements are called {name}" for name, n in names.items() if n > 1]
        uses = Counter(n for e in circuit.elements for n in e.nodes)
        may_be_free = {n for e in circuit.elements if e.kind.startswith("coupled") for n in e.nodes}  # an open end
        for e in circuit.elements:
            count, params = ELEMENTS[e.kind]
            if count and len(e.nodes) != count:
                out.append(f"{where}: {e.name} has {len(e.nodes)} nodes, {e.kind} needs {count}")
            missing = set(params) - {p.name for p in e.params}
            if missing and circuit.completeness == "full":
                out.append(f"{where}: {e.name} has no {', '.join(sorted(missing))}")
            drawn_negative = e.kind in "LC" and e.name.startswith("-")  # an arm of an ideal inverter, e.g. -L01
            if (e.kind not in ("transformer", "coupled_strips", "block", "other") and any(p.value <= 0 for p in e.params)
                    and not (drawn_negative and all(p.value < 0 for p in e.params))):
                out.append(f"{where}: {e.name} is not positive")
            if e.kind == "block":
                if not e.ref:
                    out.append(f"{where}: {e.name} does not say which circuit it is")
                elif e.ref in blocks and len(blocks[e.ref].pins) != len(e.nodes):
                    out.append(f"{where}: {e.name} and {e.ref} have different numbers of pins")
        outside = set(circuit.pins) if circuit is not facts.circuit else {
            n for p in facts.ports for n in (p.node, p.node_minus) if n}
        if circuit.elements:
            out += [f"{where}: node {n} is not in the circuit" for n in sorted(outside - set(uses) - {"0"})]
            out += [f"{where}: node {n} is connected to one element only"
                    for n, k in uses.items() if k == 1 and n not in outside | may_be_free | {"0"}]
            if not outside - {"0"}:
                out.append(f"{where}: no port is connected")
        if circuit.completeness == "full" and not circuit.elements:
            out.append(f"{where}: marked full but empty")
    models = {m.name for m in facts.models}
    for r in (*facts.requirements, *facts.results):
        unit = facts.QUANTITIES.get(r.quantity)
        if unit is None:
            out.append(f"unknown quantity {r.quantity}")
        elif r.unit != unit:
            out.append(f"{r.quantity} is in {r.unit!r}, must be in {unit!r}")
        if isinstance(r, Result):
            if r.model and r.model not in models:
                out.append(f"{r.quantity}: no model {r.model}")
            if not r.evidence:
                out.append(f"{r.quantity} = {r.value}: no evidence")
    return out
