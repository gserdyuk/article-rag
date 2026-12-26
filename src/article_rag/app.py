"""Web page: streamlit run src/article_rag/app.py

A question costs money, so nothing is sent to Claude before a button is pressed. Only public files are shown.
The search libraries take about 15 seconds to load, so they are imported by the first question, not by the page."""
import re
import threading

import pandas as pd
import streamlit as st

from article_rag import cards as card_files
from article_rag.profiles import filter_charts as charts

LIBRARY = card_files.ROOT / "data/library-bge-m3"
TRANSLATIONS = card_files.ROOT / "data/translations.json"
EXAMPLES = (
    "Во сколько раз увеличили фильтр на 150 ГГц, чтобы измерить его макет?",
    "Что даёт основную часть потерь в FBAR-фильтре на 11,7 ГГц?",
    "Как избавиться от отрицательных номиналов в безотражательном фильтре?",
)
STATUS = {"unchecked": "не проверена", "calculated": "сошлась с расчётом", "human": "проверена человеком"}


def plain(text: str) -> str:
    """Text of an article or of Claude as it is: no Markdown, formulas or links in it."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>:&])", r"\\\1", " ".join(str(text).split()))


@st.cache_resource(show_spinner="Загружаю модель поиска…")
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
    from article_rag.answer import numbered
    if answer.outcome == "none" and answer.error:
        st.error("Запрос к Claude не удался, это не отказ. " + plain(answer.error))
        return
    if answer.outcome == "none":
        st.warning("В источниках нет ответа на этот вопрос.")
    if answer.outcome == "partial":
        st.info("Источники отвечают только на часть вопроса.")
    statements, sources = numbered(answer)
    for text, marks in statements:
        st.markdown(plain(text) + " " + "".join(rf"\[{m}\]" for m in marks))
    if sources:
        st.markdown("**Источники**")
    for n, r in enumerate(sources, start=1):
        st.markdown(rf"\[{n}\] {link(r.title, r.link)}. {plain(r.section)}, с. {r.page}  " + "\n" + f"«{plain(r.quote)}»")
        with st.expander(f"Раздел целиком, источник {n}"):
            st.text(texts[r.doc, r.section_ord])
    if answer.rejected:
        st.caption(f"Отброшено утверждений без подтверждённой цитаты: {len(answer.rejected)}")
    st.caption(f"Стоимость ответа: ${answer.cost:.2f}")


def show_found(found: list) -> None:
    if not found:
        st.warning("Ничего не найдено.")
    for n, (m, text) in enumerate(found, start=1):
        st.markdown(rf"{n}\. {link(m['title'], m['link'])}. {plain(m['section'])}, с. {m['page']}")
        with st.expander(f"Текст, место {n}"):
            st.text(text)


def question_page() -> None:
    history = st.session_state.setdefault("history", [])
    example = st.selectbox("Пример вопроса", EXAMPLES, index=None, placeholder="Выберите или задайте свой ниже")
    with st.form("question"):
        question = st.text_area("Вопрос по статьям и книгам", value=example or "", height=80, max_chars=1000)
        left, right = st.columns(2)
        answer = left.form_submit_button("Ответить", type="primary", width="stretch",
                                         help="Найденные тексты уходят в Claude, 2–30 центов")
        find = right.form_submit_button("Только найти места", width="stretch",
                                        help="Без ответа. Русский вопрос переводит Claude, это доли цента")
    st.caption("Ответ стоит 2–30 центов с вашего ключа Claude. Поиск работает на этом компьютере.")
    if answer or find:
        if not question.strip():
            st.warning("Введите вопрос.")
        else:
            try:
                with st.spinner("Ищу и читаю источники, обычно до минуты, первый раз дольше…" if answer else "Ищу…"):
                    history.insert(0, (ask if answer else search)(question.strip()))
            except Exception as e:  # the page must stay usable, and earlier answers were paid for
                st.error(f"Не получилось: {plain(type(e).__name__)}: {plain(e)}")
    for item in history:
        with st.container(border=True):
            st.markdown(f"**{plain(item['question'])}**")
            if "answer" in item:
                show_answer(item["answer"], item["texts"])
            else:
                show_found(item["found"])


def readable(r) -> tuple[str, str]:
    """Value and unit for people; cards keep SI units and plain ratios."""
    factor, unit = {"Hz": (1e-9, "ГГц"), "1": (1, ""), "dB": (1, "дБ"), "s": (1e9, "нс")}.get(r.unit, (1, r.unit))
    if r.quantity == "fractional_bandwidth":
        factor, unit = 100, "%"
    sign = {"=": "", ">=": "≥ ", "<=": "≤ ", "~": "≈ "}[r.relation]
    return sign + f"{r.value * factor:.5g}".replace(".", ","), unit


def show_card(card, theme: str) -> None:
    f = card.facts
    st.subheader(plain(f.name))
    st.caption(plain(f"{card.id} · {f.realization.technology or 'технология не указана'} · карточка "
                     f"{STATUS[card.check.status]}" + (f": {card.check.note}" if card.check.note else "")))
    result = charts.response(f)
    if result:
        data, band, source = result
        st.markdown(f"**Расчётная АЧХ** ({source}). Серым отмечена полоса, заявленная в статье.")
        st.altair_chart(charts.response_chart(data, band, theme), width="stretch")
        if data["S21, дБ"].min() <= -80:
            st.caption("Значения ниже −80 дБ показаны как −80 дБ.")
    else:
        st.info("АЧХ не рассчитать: в статье нет полной схемы с номиналами или матрицы связи.")
    if f.results:
        st.markdown("**Результаты из статьи**")
        st.dataframe(pd.DataFrame([{
            "величина": charts.NAMES.get(r.quantity, r.quantity), "значение": " ".join(readable(r)).strip(),
            "данные": charts.BASES[r.basis], "модель": r.model or "",
            "условия": r.conditions, "страница": ", ".join(str(e.page) for e in r.evidence),
            "цитата": " … ".join(e.quote for e in r.evidence)} for r in f.results]), hide_index=True, width="stretch")
    if f.realization.dimensions:
        with st.expander(f"Размеры: {len(f.realization.dimensions)}"):
            st.dataframe(pd.DataFrame([{"размер": d.symbol, "мм": d.value * 1e3, "что это": d.where, "страница": d.page}
                                       for d in f.realization.dimensions]), hide_index=True, width="stretch")


def filters_page() -> None:
    folder = card_files.cards_dir()
    cards = [c for c in card_files.load(folder).values() if c.kind == "filter"]
    if not cards:
        st.info(f"Карточек пока нет: {folder}")
        return
    theme = "dark" if st.context.theme.type == "dark" else "light"
    sources = len({c.origin.source for c in cards})
    st.caption(f"Фильтров: {len(cards)}, статей: {sources}. Это пока небольшая часть статей, поэтому выводов "
               "о технологиях по этим графикам делать нельзя.")
    st.subheader("Потери и полоса")
    data, skipped = charts.bandwidth_and_loss(cards)
    if len(data):
        st.altair_chart(charts.loss_chart(data, theme), width="stretch")
        silent = len(cards) - data["номер"].nunique() - len(skipped)
        st.caption(f"У одного фильтра может быть несколько точек: измерение, моделирование, до и после настройки. "
                   f"Не показаны: без потерь в карточке — {silent}, с потерями без полосы — {len(skipped)}.")
        with st.expander("Таблица"):
            st.dataframe(data, hide_index=True, width="stretch")
    else:
        st.info("Ни в одной карточке нет потерь вместе с полосой.")
    st.subheader("Технологии")
    st.altair_chart(charts.families_chart(charts.families(cards), theme), width="stretch")
    st.divider()
    chosen = st.selectbox("Фильтр", cards, format_func=lambda c: f"{c.facts.name} ({c.id})")
    show_card(chosen, theme)


def main() -> None:
    st.set_page_config(page_title="Статьи по фильтрам", page_icon=":material/graphic_eq:", layout="centered")
    st.title("Статьи по фильтрам")
    question, filters = st.tabs(["Вопрос", "Фильтры и графики"])
    with question:
        question_page()
    with filters:
        filters_page()


main()
