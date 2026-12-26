"""Device cards in files, <source>.json. The content is described in device.py and profiles/.
Extraction costs money and cards are checked by hand, so they live apart from the index, which can be
rebuilt at any time.

Cards are kept outside this repository, in the folder ARTICLE_RAG_CARDS from .env. The two files
in cards/ are examples: the page shows them if there are no other cards."""
import json
import os
import re
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SerializeAsAny, model_validator

from .device import DeviceFacts, Model, Value
from .profiles.filters import ArticleFacts, FilterFacts

FORMAT = 2  # 1: one card per result, filters only
KINDS: dict[str, type[DeviceFacts]] = {FilterFacts.KIND: FilterFacts}
DERIVED = ("mutation", "optimized")
ROOT = Path(__file__).parents[2]


def cards_dir(kind: str = "filters") -> Path:
    """Where new cards of this kind of device go. Without the setting it is data/cards, which git ignores."""
    load_dotenv(ROOT / ".env")
    return (ROOT / (os.environ.get("ARTICLE_RAG_CARDS") or "data/cards") / kind).resolve()


def shown_dir(kind: str = "filters") -> Path:
    """Where the page reads cards: our own, or the examples of this repository after a fresh clone."""
    own = cards_dir(kind)
    return own if any(own.glob("*.json")) else ROOT / "cards"


class Origin(BaseModel):
    """Where the device comes from. Set by the program, never by the LLM."""

    kind: Literal["published", "mutation", "optimized", "synthesized", "other"]
    source: str | None = Field(None, description="for published: source id, e.g. arxiv:2110.04118")
    parent: str | None = Field(None, description="for mutation and optimized: id of the initial card")
    note: str | None = Field(None, description="free text: which mutation, which goal, which method")
    filled_by: str | None = Field(None, description="model or person that filled the facts")

    @model_validator(mode="after")
    def _complete(self):
        if self.kind == "published" and not self.source:
            raise ValueError("a published device needs a source")
        if self.kind in DERIVED and not self.parent:
            raise ValueError(f"{self.kind}: the parent card is required")
        if self.kind == "other" and not (self.note or "").strip():
            raise ValueError("other: explain the origin in the note")
        return self


class Check(BaseModel):
    """How far the card can be trusted. Set by the program or a person, never by the LLM."""

    status: Literal["unchecked", "calculated", "human"] = "unchecked"
    note: str | None = Field(None, description="what was compared and the outcome")


class Curve(BaseModel):
    """A file with a measured or calculated curve, for example Touchstone."""

    path: str
    basis: Literal["measured", "simulated", "calculated"]
    model: str | None = None
    note: str | None = None


class Correction(BaseModel):
    """The source itself is wrong. `facts` keep the stated value; use `actual` instead of it.
    Set by a person or with a person's consent, never by the LLM."""

    field: str
    stated: float
    actual: float
    reason: str


class Simulation(BaseModel):
    """Our own calculation of the device from its card. Kept apart from `facts`, which hold only what the
    source says. Set by the program, never by the LLM."""

    model: Model
    changed: str = Field("", description="what differs from the values of the source; empty if nothing does")
    results: list[Value]
    curve: str | None = Field(None, description="Touchstone file, path relative to the card file")
    date: str


class Card(BaseModel):
    format: Literal[2] = FORMAT
    id: str
    kind: str
    origin: Origin
    check: Check = Field(default_factory=Check)
    curves: list[Curve] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)
    simulations: list[Simulation] = Field(default_factory=list)
    facts: SerializeAsAny[DeviceFacts]

    @model_validator(mode="before")
    @classmethod
    def _facts_of_this_kind(cls, data):
        facts, kind = data.get("facts"), data.get("kind")
        if isinstance(facts, DeviceFacts):
            return {"kind": facts.KIND} | data
        if data.get("format") != FORMAT:
            raise ValueError(f"card format {data.get('format', 1)}, expected {FORMAT}: see scripts/cards_v1_to_v2.py")
        if kind not in KINDS:
            raise ValueError(f"unknown kind of device: {kind}")
        return data | {"facts": KINDS[kind].model_validate(facts)}

    @model_validator(mode="after")
    def _kind_matches(self):
        if self.kind not in KINDS or self.kind != self.facts.KIND:
            raise ValueError(f"{self.kind} card with facts of a {self.facts.KIND or 'nameless device'}")
        return self


def from_article(source: str, facts: ArticleFacts, filled_by: str | None = None) -> list[Card]:
    return [Card(id=f"{source}#{n}", origin=Origin(kind="published", source=source, filled_by=filled_by), facts=f)
            for n, f in enumerate(facts.filters, start=1)]


def save(folder: Path, name: str, cards: list[Card], replace: bool = False) -> Path:
    path = folder / f"{re.sub(r'[^\w.]+', '-', name)}.json"
    if path.exists() and not replace:
        raise FileExistsError(path)  # it may hold corrections made by hand
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps([c.model_dump() for c in cards], ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def load(folder: Path) -> dict[str, Card]:
    cards: dict[str, Card] = {}
    for path in sorted(folder.glob("*.json")):
        for item in json.loads(path.read_text(encoding="utf-8")):
            card = Card.model_validate(item)
            if card.id in cards:
                raise ValueError(f"{path.name}: duplicate id {card.id}")
            cards[card.id] = card
    return cards
