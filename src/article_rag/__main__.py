"""python -m article_rag sync | ask "question" | answer "question" | eval | outline DOC | read DOC | section ID"""
import argparse
import sys
from pathlib import Path

from . import catalog, evalset, evaluate, figures, quality
from .answer import answer_all, show
from .embed import BgeM3
from .faithful import check_all
from .passages import find
from .retriever import PassageRetriever
from .store import ACCESS_LEVELS, ArticleStore
from .translate import Translator

ARTICLES = Path("articles")
FIGURES = Path("data/figures")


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
    an = sub.add_parser("answer", help="answer with citations; the found texts are sent to Claude")
    an.add_argument("question", nargs="+")
    an.add_argument("--send-internal", action="store_true", help="with --internal: allow sending internal texts")
    ev = sub.add_parser("eval", help="measure search on eval/questions.yaml")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--no-translate", action="store_true", help="do not send the questions to Claude")
    ev.add_argument("--answers", action="store_true", help="check the answers too; costs money")
    fig = sub.add_parser("figures", help="read the figures of a file with Claude; costs money, then run sync")
    fig.add_argument("doc", help="path inside articles/")
    fig.add_argument("--send-internal", action="store_true", help="allow sending pages of an internal file")
    fig.add_argument("--again", action="store_true", help="replace the readings that exist")
    sub.add_parser("outline", help="sections of a file").add_argument("doc")
    sub.add_parser("read", help="full text of a file").add_argument("doc")
    sub.add_parser("section", help="full text of a section").add_argument("id", type=int)
    for p in sub.choices.values():
        p.add_argument("--internal", action="store_true", help="also show internal files")
    args = ap.parse_args()

    if args.cmd == "catalog":
        print("added:", *catalog.add_missing(ARTICLES))
        return
    if args.cmd == "figures":
        path = ARTICLES / args.doc
        if not args.doc.startswith("public/") and not args.send_internal:
            ap.error("the pages are sent to Claude, confirm with --send-internal")
        if figures.file(FIGURES, figures.file_hash(path)).exists() and not args.again:
            ap.error("the figures of this file are already read; --again replaces them")
        found, cost = figures.read(path)
        print(f"{len(found)} figures, ${cost:.2f}: {figures.save(FIGURES, path, found)}")
        return
    needs_model = args.cmd in ("sync", "ask", "answer", "eval")
    store = ArticleStore(Path("data/library-bge-m3"), BgeM3() if needs_model else None)
    allowed = ACCESS_LEVELS if args.internal else ("public",)
    if args.cmd == "sync":
        for name, docs in vars(store.sync(ARTICLES, FIGURES)).items():
            print(f"{name}: {len(docs)}", *docs, sep="\n  ")
    elif args.cmd == "eval":
        questions = evalset.load(Path("eval/questions.yaml"), ARTICLES)
        translate = None if args.no_translate else Translator(Path("data/translations.json"))
        standard = translate and args.k == 5 and not args.internal  # only this is shown on the page
        if args.answers:
            retriever = PassageRetriever(store, translate or (lambda q: q), k=args.k)
            answers = answer_all(retriever, [q.q for q in questions])
            checks = check_all(store, answers)
            print(evaluate.answers_report(questions, answers, checks))
            if standard:
                quality.save("answers", quality.answers_part(questions, answers, checks))
            return
        results = evaluate.run(store, questions, translate, allowed, args.k)
        print(evaluate.report(results, args.k))
        if standard:
            quality.save("search", quality.search_part(results, args.k, {q.id: translate(q.q) for q in questions if q.where}))
    elif args.cmd == "answer":
        if args.internal and not args.send_internal:
            ap.error("--internal: the found texts are sent to Claude, confirm with --send-internal")
        retriever = PassageRetriever(store, Translator(Path("data/translations.json")), allowed)
        for a in answer_all(retriever, args.question, args.send_internal):
            print(f"\n### {a.question}\n{show(a)}\n(stage {a.stage}, ${a.cost:.3f})")
    elif args.cmd == "outline":
        for s in store.outline(args.doc, allowed):
            print(f"{s['id']:>6}  {'  ' * s['level']}{(s['number'] or '') + ' ' + s['title']}  p. {s['page']}")
    elif args.cmd == "read":
        print(store.read_source(args.doc, allowed))
    elif args.cmd == "section":
        print(store.read_section(args.id, allowed))
    else:
        translate = Translator(Path("data/translations.json")) if not args.no_translate else lambda q: q
        for question in args.question:
            print(f"\n### {question}")
            query = translate(question)
            if query != question:
                print(f"    {query}")
            for p in find(store, query, allowed, args.k, args.type):
                part = f", part {p.part} of {p.parts}" if p.parts > 1 else ""
                print(f"\n[{p.chunk.cite}]  {p.chunk.link or p.chunk.doc}")
                print(f"section {p.section_id}{part}: {p.section}, {len(p.text)} characters, hits: {len(p.hits)}")
                print(p.text if args.full else "    " + " ".join(p.chunk.text.split())[:220])


if __name__ == "__main__":
    main()
