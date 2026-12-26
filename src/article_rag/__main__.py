"""python -m article_rag sync | ask "question" | outline DOC | read DOC | section ID"""
import argparse
import sys
from pathlib import Path

from . import catalog
from .embed import BgeM3
from .passages import find
from .store import ACCESS_LEVELS, ArticleStore
from .translate import Translator

ARTICLES = Path("articles")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="article_rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync", help="index new and changed files")
    sub.add_parser("catalog", help="fetch arXiv data for files that are not in articles/catalog.yaml")
    ask = sub.add_parser("ask", help="find passages")
    ask.add_argument("question", nargs="+")
    ask.add_argument("-k", type=int, default=5)
    ask.add_argument("--type", action="append", choices=catalog.SOURCE_TYPES, help="only sources of this type")
    ask.add_argument("--full", action="store_true", help="print whole sections, not only the best fragment")
    ask.add_argument("--no-translate", action="store_true", help="do not send the question to Claude")
    sub.add_parser("outline", help="sections of a file").add_argument("doc")
    sub.add_parser("read", help="full text of a file").add_argument("doc")
    sub.add_parser("section", help="full text of a section").add_argument("id", type=int)
    for p in sub.choices.values():
        p.add_argument("--internal", action="store_true", help="also show internal files")
    args = ap.parse_args()

    if args.cmd == "catalog":
        print("added:", *catalog.add_missing(ARTICLES))
        return
    needs_model = args.cmd in ("sync", "ask")
    store = ArticleStore(Path("data/library-bge-m3"), BgeM3() if needs_model else None)
    allowed = ACCESS_LEVELS if args.internal else ("public",)
    if args.cmd == "sync":
        for name, docs in vars(store.sync(ARTICLES)).items():
            print(f"{name}: {len(docs)}", *docs, sep="\n  ")
    elif args.cmd == "outline":
        for s in store.outline(args.doc, allowed):
            print(f"{s['id']:>6}  {'  ' * s['level']}{(s['number'] or '') + ' ' + s['title']}  p. {s['page']}")
    elif args.cmd == "read":
        print(store.read_source(args.doc, allowed))
    elif args.cmd == "section":
        print(store.read_section(args.id, allowed))
    else:
        translate = Translator(Path("data/translations.json")) if not args.no_translate else lambda q: [q]
        for question in args.question:
            print(f"\n### {question}")
            versions = translate(question)
            if len(versions) > 1:
                print(f"    {versions[1]}")
            for p in find(store, versions, allowed, args.k, args.type):
                part = f", part {p.part} of {p.parts}" if p.parts > 1 else ""
                print(f"\n[{p.chunk.cite}]  {p.chunk.link or p.chunk.doc}")
                print(f"section {p.section_id}{part}: {p.section}, {len(p.text)} characters, hits: {len(p.hits)}")
                print(p.text if args.full else "    " + " ".join(p.chunk.text.split())[:220])


if __name__ == "__main__":
    main()
