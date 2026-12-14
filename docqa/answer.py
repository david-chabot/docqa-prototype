"""
STEP 4 - ANSWERING: turn the retrieved chunks into an answer with sources.

There are two ways to write the answer, chosen by whether an LLM is given:

  * WITH AN LLM (the real design). The LLM is shown the question and the
    retrieved chunks, numbered [1], [2], ... and told to answer only from
    them and to put the number of the supporting chunk after each claim.
    Our own code then checks those numbers and uses each chunk's metadata to
    build the list of sources. The LLM never types a title or a link itself,
    so it cannot get one wrong.

  * WITHOUT AN LLM (free fallback, so the prototype runs with nothing
    installed but the embedding model). No text is generated. The passage
    containing the sentence closest in meaning to the question is quoted,
    with its source. This cannot combine facts from several places or
    rephrase, but it shows the whole pipeline working end to end.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from .chunk import Chunk
from .search import EmbeddingIndex, SearchResult

# The exact sentence used when the documents do not contain the answer. The
# LLM is told to reply with exactly this, so code can recognise it.
NOT_FOUND = "I couldn't find this in the documents."

# Fallback mode only: if even the best-matching chunk is less similar to the
# question than this, treat the question as not covered by the documents.
#
# This is a weak safeguard, and the test set shows why. Questions the
# documents DO answer scored as low as 0.21, while "Does Harbourline offer
# share options?" (which they do not answer) scored 0.53, just because it
# mentions the company. No cut-off separates the two groups, so this is set
# low enough to reject only questions that are completely off-topic.
# Deciding "the sources do not actually answer this" needs something that
# reads the text - which is the LLM's job in the full design.
MIN_SIMILARITY = 0.20

# An "LLM" here is any function that takes (instructions, message) and
# returns the model's reply as text. Keeping it that simple means a different
# model can be swapped in by writing one small function.
LLM = Callable[[str, str], str]

SYSTEM_PROMPT = f"""You answer questions for employees using ONLY the numbered sources provided.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After each claim, cite the source that supports it by its number in square brackets, like [1] or [2].
- Be brief and direct: answer the question in one to three sentences.
- If the sources do not contain the answer, reply with exactly: {NOT_FOUND}"""


@dataclass
class Answer:
    """The final result shown to the user."""

    text: str                                  # the answer, with [n] citations
    found: bool                                # False if the documents had no answer
    written_by: str                            # which method produced the text
    sources: List[Tuple[int, Chunk]] = field(default_factory=list)  # (number, chunk)
    warnings: List[str] = field(default_factory=list)


def answer_question(
    question: str,
    results: Sequence[SearchResult],
    best_similarity: float,
    embedder: EmbeddingIndex,
    llm: Optional[LLM] = None,
    llm_name: str = "",
) -> Answer:
    """Write an answer from the retrieved chunks, using the LLM if there is one."""
    if not results:
        return Answer(text=NOT_FOUND, found=False, written_by="no results")
    if llm is None:
        return _answer_without_llm(question, results, best_similarity, embedder)
    return _answer_with_llm(question, results, llm, llm_name)


# --------------------------------------------------------------------------
# With an LLM
# --------------------------------------------------------------------------

def build_prompt(question: str, results: Sequence[SearchResult]) -> str:
    """
    Lay out the retrieved chunks as numbered sources, followed by the
    question. The numbers are simply positions in this list; they are what
    the LLM cites and what verify_citations() checks.
    """
    parts = []
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        parts.append(
            f"[{number}] From \"{chunk.doc_title}\", section \"{chunk.section}\":\n{chunk.text}"
        )
    sources = "\n\n".join(parts)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def verify_citations(text: str, source_count: int) -> Tuple[List[int], List[int]]:
    """
    Check the [n] citations in the LLM's reply against the sources it was
    actually given. Returns (valid numbers, invalid numbers), each in order
    of first appearance. A number is invalid if no source has it - which
    means the LLM invented a citation.
    """
    valid: List[int] = []
    invalid: List[int] = []
    # Matches [3] and also [1, 2].
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for number in (int(n) for n in re.split(r"\s*,\s*", group)):
            target = valid if 1 <= number <= source_count else invalid
            if number not in target:
                target.append(number)
    return valid, invalid


def _answer_with_llm(
    question: str, results: Sequence[SearchResult], llm: LLM, llm_name: str
) -> Answer:
    text = llm(SYSTEM_PROMPT, build_prompt(question, results)).strip()
    written_by = f"LLM ({llm_name})" if llm_name else "LLM"

    # Did the LLM say the answer is not in the sources?
    if NOT_FOUND.lower().rstrip(".") in text.lower():
        return Answer(text=NOT_FOUND, found=False, written_by=written_by)

    valid, invalid = verify_citations(text, len(results))
    warnings: List[str] = []
    if invalid:
        warnings.append(
            f"The model cited source number(s) {invalid} that it was not given; "
            "those citations were ignored."
        )
    if not valid:
        warnings.append(
            "The model gave no valid citations, so this answer is not backed "
            "by a source and should not be trusted."
        )

    # Only the chunks the answer actually cites are listed as sources - not
    # everything that was retrieved.
    sources = [(number, results[number - 1].chunk) for number in valid]
    return Answer(text=text, found=True, written_by=written_by, sources=sources, warnings=warnings)


def make_ollama_llm(model: str, host: str = "http://localhost:11434") -> LLM:
    """
    Build an LLM function that calls a model running locally through Ollama
    (https://ollama.com), which is free. Nothing is sent over the internet:
    Ollama runs a small web server on this machine and we post to it.
    """

    def call(system: str, user: str) -> str:
        payload = {
            "model": model,
            "stream": False,                  # wait for the whole reply
            "options": {"temperature": 0},    # same input -> same output
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        request = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"Ollama returned an error ({error.code}). Is the model "
                f"downloaded? Try: ollama pull {model}"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not reach Ollama at {host}. Is it installed and running?"
            ) from error
        return reply["message"]["content"]

    return call


def make_llm(spec: str) -> LLM:
    """Turn a setting such as "ollama:llama3.2" into an LLM function."""
    provider, _, model = spec.partition(":")
    if provider == "ollama" and model:
        return make_ollama_llm(model)
    raise ValueError(f"Unknown LLM setting '{spec}'. Expected e.g. ollama:llama3.2")


# --------------------------------------------------------------------------
# Without an LLM (free fallback)
# --------------------------------------------------------------------------

def _answer_without_llm(
    question: str,
    results: Sequence[SearchResult],
    best_similarity: float,
    embedder: EmbeddingIndex,
) -> Answer:
    written_by = "no LLM - quoting the closest passage"

    # Nothing in the documents is close to the question: say so, don't guess.
    if best_similarity < MIN_SIMILARITY:
        return Answer(text=NOT_FOUND, found=False, written_by=written_by)

    # Split the top few chunks into sentences, remembering which chunk each
    # sentence came from.
    candidates: List[Tuple[str, int]] = []   # (sentence, source number)
    for number, result in enumerate(results[:3], start=1):
        for sentence in re.split(r"(?<=[.!?])\s+", result.chunk.text):
            if sentence.strip():
                candidates.append((sentence.strip(), number))

    # Embed the question and every candidate sentence, and find the sentence
    # whose meaning is closest to the question. Comparing single sentences
    # is a sharper test than comparing whole chunks: on the test set it
    # picks the right chunk for 31 of 34 questions, against 25 of 34 for
    # simply taking the first search result.
    vectors = embedder.embed([question] + [sentence for sentence, _ in candidates])
    similarities = vectors[1:] @ vectors[0]
    _sentence, number = candidates[int(similarities.argmax())]

    # Quote the whole passage that sentence came from, since the full answer
    # often needs the sentences around it as well.
    chunk = results[number - 1].chunk
    return Answer(
        text=f"\"{chunk.text}\" [{number}]",
        found=True,
        written_by=written_by,
        sources=[(number, chunk)],
    )
