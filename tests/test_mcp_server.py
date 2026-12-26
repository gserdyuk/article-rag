import asyncio

from mcp import Client

from article_rag import mcp_server
from test_answer import PAGE
from test_passages import library


def call(store, tool, **arguments):
    async def run():
        async with Client(mcp_server.create(lambda: store)) as client:
            r = await client.call_tool(tool, arguments)
            return r.is_error, r.content[0].text
    return asyncio.run(run())


def test_search_gives_text_page_and_a_section_to_read(tmp_path):
    store = library(tmp_path, PAGE)
    error, text = call(store, "search_articles", question="hairpin filter", k=1)
    assert not error and "Hairpin filter number 0" in text and "p. 1" in text and text.count("===") == 1
    section = int(text.split("section_id: ")[1].split(",")[0])
    assert call(store, "read_section", section_id=section) == (False, store.read_section(section))


def test_internal_files_are_closed(tmp_path):
    store = library(tmp_path, PAGE, access="internal")
    assert call(store, "search_articles", question="hairpin") == (False, "Nothing found.")
    section = store.db.execute("SELECT max(id) FROM section").fetchone()[0]
    hidden, absent = call(store, "read_section", section_id=section), call(store, "read_section", section_id=10**6)
    assert hidden[0] and absent[0] and hidden[1].replace(str(section), "") == absent[1].replace(str(10**6), "")


def test_long_section_is_read_in_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "LIMIT", 50)
    store = library(tmp_path, PAGE)
    whole = store.read_section(1)
    text = call(store, "read_section", section_id=1)[1]
    assert text.startswith(whole[:50]) and "offset=50" in text
    assert call(store, "read_section", section_id=1, offset=50)[1].startswith(whole[50:100])


def test_missing_library_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "LIBRARY", tmp_path / "none")

    async def run():
        async with Client(mcp_server.create()) as client:
            return await client.call_tool("search_articles", {"question": "loss"})
    r = asyncio.run(run())
    assert r.is_error and "sync" in r.content[0].text and not (tmp_path / "none").exists()
