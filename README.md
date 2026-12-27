# article-rag

Questions to technical articles and books, with answers that can be checked. The corpus is 25 arXiv articles and
8 books on microwave filters.

- **Answers with proof.** Every statement carries a verbatim quote and a link to the page of the PDF. The program looks
  for the quote in the text and drops the statement if it is not there. No answer in the sources means a refusal.
- **Data from articles.** Claude fills a card for each filter: circuit, dimensions, coupling matrix, results. The page
  draws charts from the cards and calculates the frequency response, so an extracted card can be checked.
- **Figures.** Drawings, plots and photos are read too, and an answer says when a value comes from a picture.
- **Measured quality.** The search and the answers are measured on a fixed set of questions.

Slides, [PDF](docs/presentation.pdf) or [PowerPoint with notes](docs/presentation.pptx): what it does, how it is built, how it connects to the simulators and the
circuit cards, and screens.

![Answer with a value from the text and one from a figure](docs/answer.png)

| Charts from the extracted data | Measured quality |
|---|---|
| ![Charts](docs/charts.png) | ![Quality](docs/quality.png) |

## The assignment

| Requirement | Where |
|---|---|
| A GenAI framework; the application analyses documents | LlamaIndex: [retriever.py](src/article_rag/retriever.py), [engine.py](src/article_rag/engine.py) |
| Extract data and visualize it | [extract.py](src/article_rag/extract.py), [filter_charts.py](src/article_rag/profiles/filter_charts.py), tab "Filters and charts" |
| An evaluation metric on a small data set, demonstrated | [questions.yaml](eval/questions.yaml), [evaluate.py](src/article_rag/evaluate.py), tab "Quality" |
| Optional 1. Corpus update without a rebuild | Only changed files are indexed, moved files keep their vectors: `sync` in [store.py](src/article_rag/store.py), `test_sync_touches_only_changes` |
| Optional 2. Access control | The filter works before the search, when a text is read and before anything is sent to Claude: [store.py](src/article_rag/store.py), `test_moving_to_internal_revokes_access` |
| Optional 3. Information from graphical content | [figures.py](src/article_rag/figures.py), [figure_questions.yaml](eval/figure_questions.yaml); read for one article so far |
| Optional 4. Precision, recall, faithfulness | [metrics.py](src/article_rag/metrics.py), [faithful.py](src/article_rag/faithful.py) |

## Results

Search, 25 questions, first 5 places. The questions are in Russian, the articles in English:

| Search | hit@5 | recall@5 | precision@5 | MRR |
|---|---|---|---|---|
| **Translated question, whole sections (in use)** | 0.92 | 0.78 | 0.30 | 0.78 |
| Translated question, fragments | 0.80 | 0.58 | 0.26 | 0.74 |
| Question as asked, whole sections | 0.72 | 0.56 | 0.18 | 0.51 |
| Question as asked, fragments | 0.64 | 0.44 | 0.20 | 0.49 |

Answers, 30 questions, 5 of them without an answer in the corpus:

| Measure | Result |
|---|---|
| Fully correct | 22 of 25 |
| Faithfulness: statements proved by the cited place, judged by a second request | 60 of 61 |
| Refused when there is no answer | 5 of 5 |
| Statements dropped because their quote is not in the text | 0 |

Figures, 10 questions about one article whose answer is only in a drawing, a plot or a photo:

| Before the figures were read | After |
|---|---|
| 0 of 10 | 10 of 10 |

What this does not prove: the sets are small, one question changes hit@5 by 0.04. The questions were written by Claude and
checked by Gemini (the figure questions only by Claude); the answers were compared with the expected ones by Claude.
No person has checked them yet.

**Found on the way.** The program does not only repeat an article. In arXiv:1909.00723:

- the article states εr = 3.55 for the printed plastic, but a field calculation from its own dimensions gives the
  stated 3.68 GHz only with εr = 2.55;
- the text gives 4.3 dB for the measured loss of the second filter, but in the plot it refers to, 4.3 dB is the simulated
  curve and the measured one is at 4.6 dB.

## How it works

```mermaid
flowchart LR
  PDF[PDF files] --> P[Sections, paragraphs,<br>tables, captions]
  PDF --> F[Figures read<br>by Claude]
  P --> DB[(SQLite: structure, words<br>Chroma: vectors)]
  F --> DB
  Q[Question] --> T[Translation<br>to English]
  T --> S[Vectors + words,<br>access filter]
  DB --> S
  S --> A[Claude: statements<br>with quotes]
  A --> C{Quote is in<br>the text?}
  C -->|yes| R[Answer with links]
  C -->|no| X[Dropped]
  PDF --> E[Cards of filters<br>by Claude] --> G[Charts,<br>calculated response]
```

1. The search returns whole sections, not fragments: vectors (BGE-M3, on this computer) and words (BM25), merged by rank.
2. If the sections found do not answer the question, Claude gets the whole article or a larger part of the book.
3. If that does not help either, the answer is a refusal.

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/). Without the downloads the page opens and shows the example cards and the
measured quality; questions need the articles, the model and a key.

```
uv sync
uv run streamlit run src/article_rag/app.py
```

For questions:

```
uv run python scripts/download.py articles   # 25 PDFs from arXiv
uv run python scripts/download.py model      # BGE-M3, 2.3 GB
uv run python -m article_rag sync            # index; again after any change of the files
```

Copy `.env.example` to `.env` and put your `ANTHROPIC_API_KEY` there. Each question costs 2–30 cents. The page opens only on
this computer and sends nothing to Claude before a button is pressed.

The books are not downloaded by the script. Their addresses are in [catalog.yaml](articles/catalog.yaml), the files go to
`articles/public/books/` under the names given there. `eval` needs them, questions about the articles do not.

### Commands

```
python -m article_rag ask "How does loss depend on bandwidth?"      # only find the places
python -m article_rag answer "How does loss depend on bandwidth?"   # answer with citations, 2-30 cents
python -m article_rag figures public/filters/<file>.pdf             # read the figures, about 50 cents, then sync
python -m article_rag eval                                          # quality of the search, about a minute
python -m article_rag eval --answers                                # quality of the answers, about $3
python -m article_rag catalog                                       # arXiv data for new files
python -m article_rag outline public/filters/<file>.pdf
python -m article_rag section <number>                              # a whole section; `ask` prints the number
python -m article_rag read public/filters/<file>.pdf
pytest
```

- A question that is not in English is translated by Claude, and only the translation is searched for. `ask --no-translate`
  sends nothing out. Translations are kept in `data/translations.json`.
- `--internal` also shows internal files. To send their text or pages to Claude, `--send-internal` is needed as well.
- `eval` writes its results to [results.json](eval/results.json), the page shows them. After `eval --answers` the number
  of fully correct answers (`correct`) is added by hand: somebody has to compare them with the expected ones.
- Tests that need the model are skipped without it.

From code, with any LlamaIndex engine or agent:

```python
from article_rag.engine import CitedQueryEngine
from article_rag.retriever import PassageRetriever

retriever = PassageRetriever(store, translate)
response = CitedQueryEngine(retriever).query("...")   # an answer with checked quotes, or a refusal
```

### From Claude Code

[mcp_server.py](src/article_rag/mcp_server.py) gives the search to Claude Code or another MCP client. Register it once,
with the path of your copy:

```
claude mcp add --scope user article-rag -- C:/path/to/article-rag/.venv/Scripts/python.exe -m article_rag.mcp_server
```

- `search_articles` returns whole sections with the title, the page and the link; `read_section` reads further.
- `find_filters` finds filters by type, technology, frequency, bandwidth, loss and order; `filter_card` gives the whole card,
  `filter_response` calculates S11 and S21 from its circuit, with losses if asked.
- No API key is needed: the search runs on this computer, and Claude Code itself translates the question to English.
- The texts found go to Claude, so internal files are not available there, and no option opens them.
- The quotes are not checked by a program, unlike in `answer`.
- After `sync` restart the session, otherwise new files may not be found.

## How it is stored

```
source (article, book, thesis) → file → section (tree) → element → chunk
```

- The structure is in SQLite, the vectors are in Chroma. Both are rebuilt from the PDFs.
- [catalog.yaml](articles/catalog.yaml) describes the sources. It is edited by hand and a rebuild does not touch it.
  The key is `arxiv:<number>` or `file:<path inside articles>`.
- The folder sets the access level: `articles/public/` or `articles/internal/`. PDFs are not in git. `sync` lists scans
  without a text layer under `empty`.
- Of several versions of an article one is indexed: a public one first, then the newest.
- Readings of figures cost money, so they are kept apart from the index, in `data/figures`.
- Reference lists, exercises, indexes, tables of contents, code, formulas and axis labels are not searched. They are
  visible when a section is read.
- Cards are kept in a separate private repository, set by `ARTICLE_RAG_CARDS` in `.env`; [cards](cards) has two examples.
- `scripts/extract_cards.py` fills cards from articles with Claude, one by one or as a batch for half the price. It costs money.
- `scripts/read_schematics.py` reads the circuits of the cards from the figures of an article with Claude. It costs money too.
- `scripts/optimize_card.py` fits the circuit of a card to a mask and estimates the yield for given tolerances;
  `--centre` moves the values for the best yield, `--shift` moves the filter in frequency, `--tune` shows how much tuning of every
  made filter helps. Sizes of printed filters: `optimize_sizes` in [optimize.py](src/article_rag/optimize.py).
- `scripts/evolve_filter.py` looks for new circuits of L and C that meet a mask, by random changes and selection.
- `scripts/simulate_hplane.py` calculates waveguide filters from their cards. It needs the simulator library
  `on-simulators`, which is private too; everything else works without it.
- `circuit.py` calculates S11 and S21 of a circuit of L, C, R, transmission lines, stubs and coupled lines. `planar.py` builds such a
  circuit from the sizes of a microstrip or stripline filter; it needs `on-simulators` as well. It knows
  open ends, steps in width, bends, grounding vias and any number of strips side by side (interdigital, combline).

## Limits

- Access levels are a filter in the library, not authentication: the application decides who asks.
- A value read from a plot is approximate. The quote shown for it is our description of the picture, not the article.
- Faithfulness is judged by a model, against the text or the description of the figure, not against the picture itself.
- Some formulas are lost when a PDF is parsed.
- `None` in a card means "not stated in the article".
- PyMuPDF is under the AGPL: keep it in mind before making a closed product of this.

The work plan is in [BACKLOG.md](BACKLOG.md), in Russian.
