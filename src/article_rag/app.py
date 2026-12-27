"""Web page: streamlit run src/article_rag/app.py

A question costs money, so nothing is sent to Claude before a button is pressed. Only public files are shown.
The search libraries take about 15 seconds to load, so they are imported by the first question, not by the page."""
import re
import threading

import pandas as pd
import streamlit as st

from article_rag import cards as card_files
from article_rag import quality
from article_rag.profiles import filter_charts as charts

LIBRARY = card_files.ROOT / "data/library-bge-m3"
TRANSLATIONS = card_files.ROOT / "data/translations.json"
EXAMPLES = (
    "How many times was the 150 GHz filter enlarged to measure its prototype?",
    "What causes most of the loss in the 11.7 GHz FBAR filter?",
    "How can negative element values be removed from a reflectionless filter?",
    "What is the measured minimum insertion loss of the evanescent waveguide filter with dielectric posts?",
)
STATUS = {"unchecked": "not checked", "calculated": "agrees with a calculation", "human": "checked by a person"}


def plain(text: str) -> str:
    """Text of an article or of Claude as it is: no Markdown, formulas or links in it."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>:&])", r"\\\1", " ".join(str(text).split()))


@st.cache_resource(show_spinner="Loading the search model…")
def model():
    from article_rag.embed import BgeM3
    return BgeM3(card_files.ROOT / "data/models/bge-m3"), threading.Lock()


def open_retriever():
    """SQLite works only in the thread that opened it, and Streamlit runs every click in a new one."""
    from article_rag.retriever import PassageRetriever
    from article_rag.store import ArticleStore
    from article_rag.translate import Translator
    return PassageRetriever(ArticleStore(LIBRARY, model()[0]), Translator(TRANSLATIONS))


def ask(question: str) -> dict:
    from article_rag.answer import answer_all, numbered
    with model()[1]:
        retriever = open_retriever()
        answer = answer_all(retriever, [question])[0]
        texts = {}
        for r in numbered(answer)[1]:
            row = retriever.store.db.execute(
                "SELECT id FROM section WHERE doc = ? AND ord = ?", (r.doc, r.section_ord)).fetchone()
            texts[r.doc, r.section_ord] = retriever.store.read_section(row["id"], retriever.allowed)
        retriever.store.db.close()
    return {"question": question, "answer": answer, "texts": texts}


def search(question: str) -> dict:
    with model()[1]:
        retriever = open_retriever()
        found = [n.node for n in retriever.retrieve(question)]
        retriever.store.db.close()
    return {"question": question, "found": [(n.metadata, n.text) for n in found]}


def link(title: str, url: str | None) -> str:
    return f"[{plain(title)}]({url})" if url else plain(title)


def show_answer(answer, texts: dict) -> None:
    from article_rag.answer import numbered, quoted
    if answer.outcome == "none" and answer.error:
        st.error("The request to Claude failed; this is not a refusal. " + plain(answer.error))
        return
    if answer.outcome == "none":
        st.warning("The sources do not answer this question.")
    if answer.outcome == "partial":
        st.info("The sources answer only a part of the question.")
    statements, sources = numbered(answer)
    for text, marks in statements:
        st.markdown(plain(text) + " " + "".join(rf"\[{m}\]" for m in marks))
    if sources:
        st.markdown("**Sources**")
    for n, r in enumerate(sources, start=1):
        st.markdown(rf"\[{n}\] {link(r.title, r.link)}. {plain(r.section)}, p. {r.page}  " + "\n" + plain(quoted(r)))
        with st.expander(f"Whole section, source {n}"):
            st.text(texts[r.doc, r.section_ord])
    if answer.rejected:
        st.caption(f"Statements dropped because the quote was not confirmed: {len(answer.rejected)}")
    st.caption(f"Cost of the answer: ${answer.cost:.2f}")


def show_found(found: list) -> None:
    if not found:
        st.warning("Nothing found.")
    for n, (m, text) in enumerate(found, start=1):
        st.markdown(rf"{n}\. {link(m['title'], m['link'])}. {plain(m['section'])}, p. {m['page']}")
        with st.expander(f"Text, place {n}"):
            st.text(text)


def question_page() -> None:
    history = st.session_state.setdefault("history", [])
    example = st.selectbox("Example question", EXAMPLES, index=None, placeholder="Choose one or write your own below")
    with st.form("question"):
        question = st.text_area("Question about the articles and books", value=example or "", height=80, max_chars=1000)
        left, right = st.columns(2)
        answer = left.form_submit_button("Answer", type="primary", width="stretch",
                                         help="The texts found are sent to Claude, 2–30 cents")
        find = right.form_submit_button("Only find the places", width="stretch",
                                        help="No answer. A question not in English is translated by Claude for a fraction of a cent")
    st.caption("An answer costs 2–30 cents from your Claude key. The search runs on this computer.")
    if answer or find:
        if not question.strip():
            st.warning("Enter a question.")
        else:
            try:
                with st.spinner("Searching and reading the sources, usually under a minute, longer the first time…" if answer else "Searching…"):
                    history.insert(0, (ask if answer else search)(question.strip()))
            except Exception as e:  # the page must stay usable, and earlier answers were paid for
                st.error(f"It did not work: {plain(type(e).__name__)}: {plain(e)}")
    for item in history:
        with st.container(border=True):
            st.markdown(f"**{plain(item['question'])}**")
            if "answer" in item:
                show_answer(item["answer"], item["texts"])
            else:
                show_found(item["found"])


def readable(r) -> tuple[str, str]:
    """Value and unit for people; cards keep SI units and plain ratios."""
    factor, unit = {"Hz": (1e-9, "GHz"), "1": (1, ""), "dB": (1, "dB"), "s": (1e9, "ns")}.get(r.unit, (1, r.unit))
    if r.quantity == "fractional_bandwidth":
        factor, unit = 100, "%"
    sign = {"=": "", ">=": "≥ ", "<=": "≤ ", "~": "≈ "}[r.relation]
    return sign + f"{r.value * factor:.5g}", unit


def show_card(card, theme: str) -> None:
    f = card.facts
    st.subheader(plain(f.name))
    st.caption(plain(f"{card.id} · {f.realization.technology or 'technology not stated'} · card "
                     f"{STATUS[card.check.status]}" + (f": {card.check.note}" if card.check.note else "")))
    for c in card.corrections:
        st.warning(plain(f"Error in the article: {c.field} = {c.stated:g}, correct is {c.actual:g}. {c.reason}"))
    result = charts.response(f)
    if result:
        grey = "stated in the article" if result.stated else "found on this curve at −3 dB, the article does not state it"
        st.markdown(f"**Calculated response** ({result.source}). The grey area is the "
                    f"{'stopband' if result.stated and f.response == 'bandstop' else 'passband'} {grey}.")
        st.altair_chart(charts.response_chart(result, theme), width="stretch")
        if result.data["S21, dB"].min() <= -80:
            st.caption("Values below −80 dB are shown as −80 dB.")
    else:
        st.info("The response cannot be calculated: the card has no full circuit with values, "
                "and no coupling matrix with a stated band.")
    if f.results:
        st.markdown("**Results from the article**")
        st.dataframe(pd.DataFrame([{
            "quantity": charts.NAMES.get(r.quantity, r.quantity), "value": " ".join(readable(r)).strip(),
            "data": charts.BASES[r.basis], "model": r.model or "",
            "conditions": r.conditions, "page": ", ".join(str(e.page) for e in r.evidence),
            "quote": " … ".join(e.quote for e in r.evidence)} for r in f.results]), hide_index=True, width="stretch")
    for n, s in enumerate(card.simulations, start=1):
        st.markdown(f"**Our calculation {n}: {plain(s.model.name)}.** " + (
            f"Changed against the article: {plain(s.changed)}." if s.changed else "All values are as in the article."))
        st.dataframe(pd.DataFrame([{"quantity": charts.NAMES.get(r.quantity, r.quantity),
                                    "value": " ".join(readable(r)).strip(), "conditions": r.conditions}
                                   for r in s.results]), hide_index=True, width="stretch")
        path = card_files.shown_dir() / s.curve if s.curve else None
        if path and path.is_file():
            st.altair_chart(charts.simulation_chart(charts.touchstone(path), theme), width="stretch")
        if s.model.limits:
            st.caption(plain(f"Limits: {s.model.limits}"))
    if f.realization.dimensions:
        with st.expander(f"Dimensions: {len(f.realization.dimensions)}"):
            st.dataframe(pd.DataFrame([{"dimension": d.symbol, "mm": d.value * 1e3, "where": d.where, "page": d.page}
                                       for d in f.realization.dimensions]), hide_index=True, width="stretch")


def filters_page() -> None:
    folder = card_files.shown_dir()
    cards = [c for c in card_files.load(folder).values() if c.kind == "filter"]
    if not cards:
        st.info(f"No cards yet: {folder}")
        return
    theme = "dark" if st.context.theme.type == "dark" else "light"
    sources = len({c.origin.source for c in cards})
    st.caption(f"Filters: {len(cards)}, articles: {sources}. This is a small part of the articles so far, "
               "so these charts do not support conclusions about technologies.")
    if folder == card_files.ROOT / "cards":
        st.caption("These are the example cards of the repository; ARTICLE_RAG_CARDS in .env sets another folder.")
    st.subheader("Loss and bandwidth")
    data, skipped = charts.bandwidth_and_loss(cards)
    if len(data):
        st.altair_chart(charts.loss_chart(data, theme), width="stretch")
        silent = len(cards) - data["id"].nunique() - len(skipped)
        st.caption(f"One filter may have several points: measured, simulated, before and after tuning. "
                   f"Not shown: {silent} without a loss in the card, {len(skipped)} with a loss but no bandwidth.")
        with st.expander("Table"):
            st.dataframe(data, hide_index=True, width="stretch")
    else:
        st.info("No card has a loss together with a bandwidth.")
    st.subheader("Technologies")
    st.altair_chart(charts.families_chart(charts.families(cards), theme), width="stretch")
    st.divider()
    chosen = st.selectbox("Filter", cards, format_func=lambda c: f"{c.facts.name} ({c.id})")
    show_card(chosen, theme)


def quality_page() -> None:
    results = quality.load()
    if not results:
        st.info("Not measured yet: python -m article_rag eval")
        return
    if s := results.get("search"):
        st.subheader("Search")
        st.caption(f"{len(s['questions'])} questions with known right sections, the first {s['k']} places found. "
                   f"Measured on {s['date']}. One question changes hit@{s['k']} by {1 / len(s['questions']):.2f}, "
                   "so small differences mean nothing.")
        used = next(v for v in s["variants"] if (v["language"], v["unit"]) == quality.USED)
        for column, (m, (name, meaning)) in zip(st.columns(4), quality.METRICS.items()):
            column.metric(name.format(k=s["k"]), f"{used[m]:.2f}", help=meaning.format(k=s["k"]))
        with st.expander("What the metrics mean"):
            for name, meaning in quality.METRICS.values():
                st.markdown(f"**{name.format(k=s['k'])}.** {meaning.format(k=s['k'])}")
        st.markdown("**What helps the search.** The questions are in Russian, the articles in English. The page translates "
                    "the question and returns whole sections (coloured); the other ways are grey.")
        table = quality.variants_table(s)
        theme = "dark" if st.context.theme.type == "dark" else "light"
        st.altair_chart(quality.variants_chart(table, charts.HUES[theme][0]))
        with st.expander("Table"):
            st.dataframe(table.pivot(index="search", columns="metric", values="value")
                         .loc[list(quality.VARIANTS.values()), list(dict.fromkeys(table["metric"]))].round(2), width="stretch")
        with st.expander("Every question, misses first"):
            st.dataframe(quality.questions_table(s), hide_index=True, width="stretch")
    if a := results.get("answers"):
        st.subheader("Answers")
        st.caption(plain(f"{a['asked']} questions with an answer in the sources and {a['unanswerable']} without. "
                         f"Measured on {a['date']}.") + (" " + plain(a["note"]) if a.get("note") else ""))
        shown = [
            ("Fully correct", f"{a['correct']} of {a['asked']}" if "correct" in a else "not compared yet",
             "Compared with the expected answers." + (f" Compared by {a['correct_by']}." if a.get("correct_by") else "")),
            ("Faithfulness", f"{a['proved']} of {a['statements']}",
             "Statements that the cited place proves. Judged by a second request to Claude, which does not see the expected answer."),
            ("Right refusals", f"{a['refused']} of {a['unanswerable']}",
             "Questions without an answer in the sources, where the system said so and invented nothing."),
            ("Answered", f"{a['answered']} of {a['asked']}", "Questions with an answer in the sources that got one."),
        ]
        for column, (name, value, meaning) in zip(st.columns(4), shown):
            column.metric(name, value, help=meaning)
        with st.expander("What these numbers mean"):
            for name, _, meaning in shown:
                st.markdown(f"**{name}.** {plain(meaning)}")
        st.caption(plain(f"Statements dropped because their quote is not in the text: {a['without_quote']}. "
                         f"Cost of the run: ${a['cost']:.2f}."))


    if f := results.get("figures"):
        st.subheader("Figures")
        st.caption(plain(f"{f['asked']} questions whose answer is only in a figure, from {f['articles']} article. "
                         f"Measured on {f['date']}. {f['note']}"))
        before, after = st.columns(2)
        before.metric("Right with the text alone", f"{f['before']} of {f['asked']}")
        after.metric("Right with the figures read", f"{f['after']} of {f['asked']}")


def main() -> None:
    st.set_page_config(page_title="Filter articles", page_icon=":material/graphic_eq:", layout="centered")
    st.title("Filter articles")
    question, filters, measured = st.tabs(["Question", "Filters and charts", "Quality"])
    with question:
        question_page()
    with filters:
        filters_page()
    with measured:
        quality_page()


main()
