import pytest
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import ResponseMode, get_response_synthesizer
from llama_index.core.llms import MockLLM

from article_rag.engine import CitedQueryEngine
from article_rag.passages import find
from article_rag.retriever import PassageRetriever
from test_answer import PAGE, Claude, reply
from test_passages import library


def test_nodes_are_the_passages_of_the_search(tmp_path):
    store = library(tmp_path, PAGE)
    nodes, found = PassageRetriever(store, k=3).retrieve("coupling matrix"), find(store, "coupling matrix", k=3)
    assert len(found) > 1 and [n.text for n in nodes] == [p.text for p in found]
    m = nodes[0].metadata
    assert (m["section"], m["page"], m["doc"]) == (found[0].section, found[0].page, found[0].chunk.doc)
    assert "chunk_id" not in nodes[0].node.get_content("llm")


def test_question_is_translated_once(tmp_path):
    asked = []
    PassageRetriever(library(tmp_path, PAGE), lambda q: asked.append(q) or "hairpin").retrieve("шпилечный")
    assert asked == ["шпилечный"]


def test_internal_files_are_not_retrieved_by_default(tmp_path):
    store = library(tmp_path, PAGE, access="internal")
    assert PassageRetriever(store).retrieve("hairpin") == []
    everything = PassageRetriever(store, allowed=("public", "internal"))
    assert everything.retrieve("hairpin")
    with pytest.raises(PermissionError):
        CitedQueryEngine(everything, ask=Claude()).query("hairpin")


def test_engine_returns_cited_quotes_and_refusals(tmp_path):
    retriever = PassageRetriever(library(tmp_path, PAGE), k=1)
    r = CitedQueryEngine(retriever, ask=Claude(reply("Hairpin filter number 0"))).query("hairpin filter")
    assert r.metadata["outcome"] == "full" and "[1]" in str(r)
    assert [n.text for n in r.source_nodes] == ["Hairpin filter number 0"] and r.source_nodes[0].metadata["page"] == 1
    r = CitedQueryEngine(retriever, ask=Claude(reply(outcome="none"), reply(outcome="none"))).query("hairpin filter")
    assert r.metadata["outcome"] == "none" and not r.source_nodes


def test_works_with_a_standard_llamaindex_engine(tmp_path):
    synthesizer = get_response_synthesizer(llm=MockLLM(), response_mode=ResponseMode.COMPACT)
    engine = RetrieverQueryEngine(PassageRetriever(library(tmp_path, PAGE), k=2), synthesizer)
    r = engine.query("measured loss")
    assert "1.3 dB" in str(r) and len(r.source_nodes) == 2
