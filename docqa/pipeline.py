"""
THE WHOLE PIPELINE IN ONE PLACE.

Done once, when DocQA is created ("ingestion"):
    1. parse every file in the documents folder      (parse.py)
    2. split each into chunks with metadata          (chunk.py)
    3. build the keyword index and embed every chunk (search.py)

Done for every question, in DocQA.ask():
    4. run both searches and merge the ranked lists  (search.py)
    5. write an answer from the top chunks, and list
       the chunks it cites as sources                (answer.py)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from .answer import LLM, Answer, answer_question, make_llm
from .chunk import Chunk, chunk_document
from .parse import SUPPORTED_SUFFIXES, parse_document
from .search import HybridSearcher, SearchResult


def load_chunks(docs_dir: Path) -> List[Chunk]:
    """Steps 1 and 2: parse and chunk every supported file in a folder."""
    chunks: List[Chunk] = []
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        document = parse_document(path)
        # first_id keeps chunk IDs unique across all documents.
        chunks.extend(chunk_document(document, first_id=len(chunks)))
    if not chunks:
        raise ValueError(f"No readable documents found in {docs_dir}")
    return chunks


class DocQA:
    """Answers questions from the documents in a folder."""

    def __init__(self, docs_dir: str = "docs", llm_spec: Optional[str] = None):
        """
        docs_dir: folder of .md, .txt and .pdf files.
        llm_spec: e.g. "ollama:llama3.2" to have a local LLM write answers.
                  Leave as None to run without an LLM (free fallback).
        """
        self.chunks = load_chunks(Path(docs_dir))
        self.searcher = HybridSearcher(self.chunks)   # step 3
        self.llm_name = llm_spec or ""
        self.llm: Optional[LLM] = make_llm(llm_spec) if llm_spec else None

    def ask(
        self, question: str, top_k: int = 5, mode: str = "hybrid"
    ) -> Tuple[Answer, List[SearchResult]]:
        """
        Answer one question. Returns the answer and also the raw search
        results, so callers can show or measure what was retrieved.
        """
        results = self.searcher.search(question, top_k=top_k, mode=mode)  # step 4

        # How close in meaning is the single best chunk? Used by the
        # no-LLM fallback to decide "not found".
        best_similarity = self.searcher.embedding_index.search(question, 1)[0][1]

        answer = answer_question(                                          # step 5
            question,
            results,
            best_similarity=best_similarity,
            embedder=self.searcher.embedding_index,
            llm=self.llm,
            llm_name=self.llm_name,
        )
        return answer, results
