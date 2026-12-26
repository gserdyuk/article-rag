"""Answers with checked quotes as a LlamaIndex query engine: engine.query("question")."""
from collections.abc import Callable

from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.base.response.schema import Response
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from .answer import Reply, answer_all, ask_claude, show
from .retriever import PassageRetriever


class CitedQueryEngine(BaseQueryEngine):
    """`source_nodes` are the cited quotes, not everything the search found. A refusal has none."""

    def __init__(self, retriever: PassageRetriever, send_internal: bool = False,
                 ask: Callable[[str], tuple[Reply, float]] = ask_claude):
        super().__init__(callback_manager=None)
        self.retriever, self.send_internal, self.ask = retriever, send_internal, ask

    def retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self.retriever.retrieve(query_bundle)

    def _get_prompt_modules(self) -> dict:
        return {}

    def _query(self, query_bundle: QueryBundle) -> Response:
        a = answer_all(self.retriever, [query_bundle.query_str], self.send_internal, self.ask)[0]
        nodes = [NodeWithScore(node=TextNode(text=r.quote, metadata={
            "title": r.title, "section": r.section, "page": r.page, "link": r.link, "doc": r.doc, "statement": text}))
            for text, references in a.statements for r in references]
        return Response(show(a), nodes, {"outcome": a.outcome, "stage": a.stage, "cost": a.cost, "error": a.error})

    async def _aquery(self, query_bundle: QueryBundle) -> Response:
        return self._query(query_bundle)  # the library is used from one thread
