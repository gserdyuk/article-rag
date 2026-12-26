"""BGE-M3 dense embeddings on CPU through ONNX Runtime: no PyTorch, no network."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer, Truncation


class BgeM3:
    def __init__(self, model_dir: Path = Path("data/models/bge-m3"), max_tokens: int = 1024, batch: int = 8):
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer.truncation = Truncation(max_length=max_tokens)
        tokenizer.padding = Padding(pad_id=1, pad_token="<pad>")
        self._tok = tokenizer.compile()
        self._run = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self._batch = batch

    def __call__(self, texts: list[str]) -> list[list[float]]:
        out: list = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths: less padding
        for start in range(0, len(order), self._batch):
            part = order[start : start + self._batch]
            enc = self._tok.encode_batch([texts[i] for i in part])
            hidden = self._run.run(
                ["token_embeddings"],
                {
                    "input_ids": np.array([e.ids for e in enc], np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], np.int64),
                },
            )[0]
            cls = hidden[:, 0]  # BGE-M3 uses the first token, not the mean
            cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            for i, v in zip(part, cls):
                out[i] = v.tolist()
        return out
