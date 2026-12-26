"""The search as a LlamaIndex retriever: any LlamaIndex engine, agent or tool can use it."""
from collections.abc import Callable, Sequence

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from .passages import find
from .store import ArticleStore

SERVICE = ["doc", "chunk_id", "access", "sections"]  # for programs, not shown to an LLM


class PassageRetriever(BaseRetriever):
    """Returns whole passages with the data needed for a citation. Only levels listed in `allowed` are found, but
    LlamaIndex may send the found texts to a model: with "internal" in `allowed` that is the caller's decision."""

    def __init__(self, store: ArticleStore, translate: Callable[[str], str] = lambda q: q,
                 allowed: Sequence[str] = ("public",), k: int = 5, types: Sequence[str] | None = None):
        super().__init__()
        self.store, self.translate, self.allowed, self.k, self.types = store, translate, tuple(allowed), k, types

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        """The best first. There is no score: places in two rankings are merged, similarity is not measured."""
        found = find(self.store, self.translate(query_bundle.query_str), self.allowed, self.k, self.types)
        return [NodeWithScore(node=TextNode(
            id_=f"{p.section_id}:{p.part}", text=p.text, excluded_llm_metadata_keys=SERVICE,
            excluded_embed_metadata_keys=SERVICE,
            metadata={"title": p.chunk.title, "authors": ", ".join(p.chunk.authors), "year": p.chunk.year,
                      "type": p.chunk.type, "section": p.section, "page": p.page, "page_to": p.page_to,
                      "link": p.chunk.link, "doc": p.chunk.doc, "chunk_id": p.chunk.id, "access": p.chunk.access,
                      "sections": list(p.covers)})) for p in found]
