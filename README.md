# Document Q&A prototype

Answers questions from a folder of company documents and shows which document and section each answer came from. Everything runs on your own machine for free.

## Setup

You need Python 3.12 or newer (check with `python3 --version`). On macOS or Linux:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

If your `python3` is older, [uv](https://docs.astral.sh/uv/) can fetch a suitable Python for you: run `uv venv --python 3.12 .venv`, then `uv pip install --python .venv/bin/python -r requirements.txt`.

On Windows, use `.venv\Scripts\python` wherever these instructions say `.venv/bin/python`.

The install is about 1 GB, mostly the PyTorch library that the embedding model runs on. The first run also downloads a small free embedding model (about 90 MB). After that no internet connection is needed.

## Use it

```bash
.venv/bin/python ask.py "How much holiday do I get?" --show-search
```

```bash
.venv/bin/python evaluate.py
```

`ask.py` with no question keeps prompting until you enter an empty line. `--show-search` prints how the keyword search and the embedding search each ranked the chunks.

## How it works

| Step | File | Uses a model? |
|---|---|---|
| 1. Parse `.md`, `.txt`, `.pdf` into text | `docqa/parse.py` | No |
| 2. Split into chunks, each labelled with document, section, page, link | `docqa/chunk.py` | No |
| 3a. Keyword search (BM25) | `docqa/search.py` | No |
| 3b. Embedding search | `docqa/search.py` | Yes: a pretrained embedding model |
| 3c. Merge the two ranked lists (reciprocal rank fusion) | `docqa/search.py` | No |
| 4. Write the answer and list its sources | `docqa/answer.py` | Optional LLM |

`docqa/pipeline.py` runs the steps in order. Steps 1 to 3 (building the indexes) happen once at start-up; searching and answering happen per question.

## The answering step

- **Without an LLM (default):** nothing is generated. The passage closest in meaning to the question is quoted with its source. This needs nothing extra installed.
- **With a free local LLM:** install [Ollama](https://ollama.com), download a model with `ollama pull llama3.2`, then add `--llm ollama:llama3.2` to either command. The LLM sees the question and the top five chunks, numbered, and must cite a number after each claim. The code checks every cited number against the chunks it supplied and builds the source list from the chunk metadata.

## Test data

- `docs/` holds six documents for a fictional company, Harbourline Freight: four Markdown, one plain text, one two-page PDF.
- `tests/questions.json` holds 38 questions: 34 with the document and section that answers each, and 4 that the documents cannot answer.

## Results on the test set

Right chunk found, out of 34 answerable questions:

| Search | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Keyword only | 23 | 27 | 28 |
| Embedding only | 27 | 32 | 32 |
| Hybrid | 25 | 33 | 34 |

Keyword search gets all five exact-code questions (such as "What is form HR-207 for?") and embedding search gets all 17 reworded questions (such as "holiday allowance" for "annual leave entitlement"); each is weak where the other is strong. Hybrid is the only one that has the right chunk in the top five every time, which is what matters when an LLM reads those five chunks.

Without an LLM, 31 of 34 answers quote the right passage, and 1 of 4 unanswerable questions is correctly reported as not found.

## Known limits

- **"Not found" is unreliable without an LLM.** A similarity score cannot tell "on topic but not answered" from "answered"; see the comment on `MIN_SIMILARITY` in `docqa/answer.py`.
- **The Ollama path has not been run against a real model.** Ollama was not installed when this was built. The prompt building and citation checking were tested with a stand-in model.
- **Settings are tuned on the same 38 questions they are scored on**, so the numbers above are optimistic. A real project would hold back separate questions for scoring.
- **Scanned PDFs are not supported**; they need OCR first.
- **A PDF citation gives the page a section starts on**, even if the section runs onto the next page.
- **Everyone can see every document.** A real system must only retrieve documents the asker is allowed to read.
