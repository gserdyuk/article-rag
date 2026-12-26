"""What a fresh clone lacks: python scripts/download.py articles | model

articles: 25 public PDFs from arXiv, the names are taken from articles/public/filters/README.md.
model: BGE-M3 in ONNX from Hugging Face, 2.3 GB. Files that exist are skipped."""
import argparse
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
FILTERS = ROOT / "articles/public/filters"
MODEL = ROOT / "data/models/bge-m3"
MODEL_URL = "https://huggingface.co/BAAI/bge-m3/resolve/5617a9f61b028005a4858fdac845db406aefb181/onnx/"
MODEL_FILES = ("config.json", "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json",
               "Constant_7_attr__value", "model.onnx", "model.onnx_data")


def articles() -> list[tuple[str, Path]]:
    text = (FILTERS / "README.md").read_text(encoding="utf-8")
    names = dict.fromkeys(re.findall(r"\((\d{4}\.\d{4,5}v\d+_[\w.\-]+\.pdf)\)", text))
    return [(f"https://arxiv.org/pdf/{name.split('_')[0]}", FILTERS / name) for name in names]


def model() -> list[tuple[str, Path]]:
    return [(MODEL_URL + name, MODEL / name) for name in MODEL_FILES]


def fetch(url: str, path: Path) -> None:
    """The file gets its name only when it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "article-rag"})
    with urllib.request.urlopen(request, timeout=60) as reply, part.open("wb") as out:
        size, done = int(reply.headers.get("Content-Length") or 0), 0
        while block := reply.read(1 << 20):
            out.write(block)
            done += len(block)
    if size and done != size:
        raise OSError(f"{url}: {done} bytes of {size}")
    if path.suffix == ".pdf" and part.read_bytes()[:5] != b"%PDF-":
        raise OSError(f"{url}: not a PDF")
    part.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("articles", "model"))
    what = ap.parse_args().what
    for url, path in (articles if what == "articles" else model)():
        if path.exists():
            print("have", path.name)
            continue
        print("get ", path.name, flush=True)
        fetch(url, path)
        if what == "articles":
            time.sleep(3)  # arXiv asks for a pause between requests


if __name__ == "__main__":
    main()
