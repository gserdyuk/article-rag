"""Filter cards in files, <source>.json. Extraction costs money and cards are checked by hand,
so they live apart from the index, which can be rebuilt at any time.

Cards are saved outside this repository, in the folder ARTICLE_RAG_CARDS from .env. The two files
in cards/ are examples of the format."""
import json
import os
import re
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

from .profiles.filters import ArticleFacts, FilterFacts

DERIVED = ("mutation", "optimized")
ROOT = Path(__file__).parents[2]
EXAMPLES = ROOT / "cards"


def cards_dir(kind: str = "filters") -> Path:
    """Where new cards of this kind of device go. Without the setting it is data/cards, which git ignores."""
    load_dotenv(ROOT / ".env")
    return (ROOT / (os.environ.get("ARTICLE_RAG_CARDS") or "data/cards") / kind).resolve()


class Origin(BaseModel):
    """Where the filter comes from. Set by the program, never by the LLM."""

    kind: Literal["published", "mutation", "optimized", "synthesized", "other"]
    source: str | None = Field(None, description="for published: source id, e.g. arxiv:2110.04118")
    parent: str | None = Field(None, description="for mutation and optimized: id of the initial card")
    note: str | None = Field(None, description="free text: which mutation, which goal, which method")

    @model_validator(mode="after")
    def _complete(self):
        if self.kind == "published" and not self.source:
            raise ValueError("a published filter needs a source")
        if self.kind in DERIVED and not self.parent:
            raise ValueError(f"{self.kind}: the parent card is required")
        if self.kind == "other" and not (self.note or "").strip():
            raise ValueError("other: explain the origin in the note")
        return self


class Card(BaseModel):
    id: str
    origin: Origin
    facts: FilterFacts


def from_article(source: str, facts: ArticleFacts) -> list[Card]:
    return [Card(id=f"{source}#{n}", origin=Origin(kind="published", source=source), facts=f)
            for n, f in enumerate(facts.filters, start=1)]


def save(folder: Path, name: str, cards: list[Card], replace: bool = False) -> Path:
    path = folder / f"{re.sub(r'[^\w.]+', '-', name)}.json"
    if path.exists() and not replace:
        raise FileExistsError(path)  # it may hold corrections made by hand
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps([c.model_dump() for c in cards], ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def load(*folders: Path) -> dict[str, Card]:
    cards: dict[str, Card] = {}
    for path in (p for folder in folders for p in sorted(folder.glob("*.json"))):
        for item in json.loads(path.read_text(encoding="utf-8")):
            card = Card.model_validate(item)
            if card.id in cards:
                raise ValueError(f"{path.name}: duplicate id {card.id}")
            cards[card.id] = card
    return cards
