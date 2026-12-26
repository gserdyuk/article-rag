import io
import runpy
from pathlib import Path

import pytest

SCRIPT = runpy.run_path(str(Path(__file__).parents[1] / "scripts/download.py"))


def test_every_article_of_the_list_has_an_address():
    found = SCRIPT["articles"]()
    assert len(found) == 25 and all(url.startswith("https://arxiv.org/pdf/") and "v" in url for url, _ in found)
    assert ("https://arxiv.org/pdf/1909.00723v1", "1909.00723v1_evanescent_waveguide.pdf") in [(u, p.name) for u, p in found]


@pytest.mark.parametrize("body, size, ok", [(b"%PDF-1.5 x", 10, True), (b"%PDF-1.5 x", 99, False), (b"<html>busy", 10, False)])
def test_a_broken_download_does_not_look_like_a_file(tmp_path, monkeypatch, body, size, ok):
    reply = io.BytesIO(body)
    reply.headers = {"Content-Length": str(size)}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: reply)
    if ok:
        SCRIPT["fetch"]("https://x", tmp_path / "a.pdf")
    else:
        with pytest.raises(OSError):
            SCRIPT["fetch"]("https://x", tmp_path / "a.pdf")
    assert (tmp_path / "a.pdf").exists() == ok
