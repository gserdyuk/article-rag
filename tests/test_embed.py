from pathlib import Path

import numpy as np
import pytest

MODEL = Path("data/models/bge-m3")
pytestmark = pytest.mark.skipif(not (MODEL / "model.onnx_data").exists(), reason="BGE-M3 is not downloaded")


@pytest.fixture(scope="module")
def bge():
    from article_rag.embed import BgeM3
    return BgeM3(MODEL)


def test_russian_question_finds_english_text(bge):
    texts = [
        "Insertion loss of the bandpass filter grows as the fractional bandwidth gets narrower.",
        "The hairpin resonator is folded to reduce the board area.",
        "PIN diodes switch the resonators between two frequency bands.",
        "The authors thank the foundation for financial support.",
    ]
    questions = [
        "Как потери фильтра зависят от ширины полосы?",
        "Как уменьшить размер резонатора на плате?",
        "Чем переключают диапазоны фильтра?",
    ]
    t, q = np.array(bge(texts)), np.array(bge(questions))
    assert t.shape == (4, 1024) and np.allclose(np.linalg.norm(t, axis=1), 1)
    print(np.round(q @ t.T, 2))
    assert (q @ t.T).argmax(axis=1).tolist() == [0, 1, 2]


def test_batching_does_not_change_vectors(bge):
    texts = ["short", "a much longer sentence about coupled resonator filters and their couplings"]
    assert np.allclose(bge(texts), [bge([x])[0] for x in texts], atol=1e-3)
