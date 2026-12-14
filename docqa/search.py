"""
STEP 3 - SEARCH: find the chunks most relevant to a question.

Three parts, matching the three ideas in "hybrid search":

  1. KeywordIndex   - plain Python. Scores chunks by the words they share
                      with the question (the BM25 formula). Good at exact
                      terms such as "HR-207".
  2. EmbeddingIndex - calls a pretrained embedding model. Scores chunks by
                      closeness in meaning. Good at paraphrases such as
                      "holiday allowance" vs "annual leave entitlement".
  3. reciprocal_rank_fusion - plain Python. Merges the two ranked lists.

HybridSearcher at the bottom ties them together.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chunk import Chunk

# A small, free, widely used embedding model (about 90 MB). It is downloaded
# from Hugging Face the first time it is used and then runs entirely on this
# machine: no API key, no cost per call, and no document text leaves the
# computer. It turns any text into a list of 384 numbers.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Where computed chunk embeddings are saved so later runs start instantly.
CACHE_DIR = Path(".cache")

# A (chunk number, score) pair. Lists of these, best first, are how every
# search in this file reports its results.
Scored = Tuple[int, float]


# --------------------------------------------------------------------------
# 1. KEYWORD SEARCH (BM25) - no models involved, just counting words
# --------------------------------------------------------------------------

# Very common words carry no information about the topic, so we ignore them.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "me",
    "my", "of", "on", "or", "that", "the", "there", "to", "we", "what",
    "when", "which", "who", "will", "with", "you", "your",
}


def tokenize(text: str) -> List[str]:
    """
    Break text into lowercase search terms.

    Codes with hyphens are kept whole AND split, so "HR-207" produces
    "hr-207", "hr" and "207". Keeping it whole is what lets a question about
    HR-207 land on exactly the right chunk and not on HR-204.

    The final step is a deliberately crude form of stemming: dropping a
    trailing "s" so "claims" matches "claim". Real systems use a proper
    stemmer; this is enough to show the idea.
    """
    tokens: List[str] = []
    for word in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        parts = [word] + (word.split("-") if "-" in word else [])
        for part in parts:
            if part in STOPWORDS:
                continue
            if len(part) > 3 and part.endswith("s") and not part.endswith("ss"):
                part = part[:-1]
            tokens.append(part)
    return tokens


class KeywordIndex:
    """
    BM25 keyword search, written out in full so nothing is hidden.

    BM25 gives a chunk a higher score when:
      * it contains the question's words, and more so if they repeat
        (with diminishing returns - the 10th mention adds little);
      * those words are rare across all chunks (a match on "mileage" says
        more than a match on "company");
      * the chunk is short (a match in a short chunk is less likely to be
        a coincidence than a match in a long one).
    """

    K1 = 1.5   # how quickly repeated words stop adding to the score
    B = 0.75   # how strongly to correct for chunk length (0 = not at all)

    def __init__(self, texts: Sequence[str]):
        # Count how often each term appears in each chunk.
        self.term_counts: List[Counter] = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)

        # For each term, the number of chunks that contain it at all.
        chunks_containing: Counter = Counter()
        for counts in self.term_counts:
            chunks_containing.update(counts.keys())

        # Rarity weight ("inverse document frequency"): large for terms found
        # in few chunks, near zero for terms found in almost all of them.
        total = len(texts)
        self.rarity: Dict[str, float] = {
            term: math.log(1 + (total - n + 0.5) / (n + 0.5))
            for term, n in chunks_containing.items()
        }

    def search(self, query: str, limit: int) -> List[Scored]:
        """Return up to `limit` chunks that share words with the query."""
        query_terms = set(tokenize(query))
        results: List[Scored] = []
        for index, counts in enumerate(self.term_counts):
            score = 0.0
            length_ratio = self.lengths[index] / self.average_length
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                # The BM25 formula for one term in one chunk.
                score += self.rarity[term] * (
                    frequency * (self.K1 + 1)
                    / (frequency + self.K1 * (1 - self.B + self.B * length_ratio))
                )
            if score > 0:  # chunks sharing no words are not results at all
                results.append((index, score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:limit]


# --------------------------------------------------------------------------
# 2. EMBEDDING SEARCH - this is the part that calls a pretrained model
# --------------------------------------------------------------------------

class EmbeddingIndex:
    """
    Semantic search using a pretrained embedding model.

    Setup (once): every chunk is passed through the model to get its vector,
    and the vectors are stacked into one table with a row per chunk.

    Per question: the question is passed through the SAME model, and its
    vector is compared with every row. The model is not trained or changed
    by any of this; it is only being used.
    """

    def __init__(self, texts: Sequence[str], model_name: str = EMBEDDING_MODEL_NAME):
        # Imported here, not at the top of the file, because loading this
        # library takes a few seconds and keyword-only use does not need it.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()   # keep the output quiet

        # Use the copy of the model already on this machine if there is one
        # (no network needed). Only the very first run has to download it.
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            print(f"Downloading the embedding model {model_name} (first run only)...")
            self.model = SentenceTransformer(model_name)
        self.vectors = self._load_or_compute(texts, model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """
        Turn texts into vectors. normalize_embeddings=True scales every
        vector to length 1, which makes "cosine similarity" (the angle
        between two vectors) a simple multiply-and-add - see search().
        """
        return self.model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )

    def _load_or_compute(self, texts: Sequence[str], model_name: str) -> np.ndarray:
        """
        Embedding all the chunks is the slow part, and the result only
        changes when the documents change. So save it to disk, under a name
        derived from the exact text and model, and reuse it next time.
        """
        fingerprint = hashlib.sha256(
            (model_name + "\x00" + "\x00".join(texts)).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = CACHE_DIR / f"embeddings-{fingerprint}.npy"
        if cache_file.exists():
            return np.load(cache_file)
        vectors = self.embed(texts)
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(cache_file, vectors)
        return vectors

    def search(self, query: str, limit: int) -> List[Scored]:
        """Return the `limit` chunks closest in meaning to the query."""
        query_vector = self.embed([query])[0]
        # One multiplication compares the question with every chunk at once.
        # Each result is a cosine similarity: about 1 means "same meaning",
        # about 0 means "unrelated".
        similarities = self.vectors @ query_vector
        best = np.argsort(-similarities)[:limit]
        return [(int(i), float(similarities[i])) for i in best]


# --------------------------------------------------------------------------
# 3. MERGING THE TWO LISTS - reciprocal rank fusion (RRF)
# --------------------------------------------------------------------------

def reciprocal_rank_fusion(ranked_lists: Sequence[List[Scored]], k: int = 60) -> List[Scored]:
    """
    Merge several ranked lists into one.

    BM25 scores and cosine similarities are on unrelated scales, so adding
    them makes no sense. RRF ignores the scores and uses only positions: a
    chunk earns 1 / (k + position) from each list it appears in, and the
    points are added up. A chunk near the top of both lists wins; a chunk at
    the top of only one list still does well.

    k (60 is the conventional value) stops first place from completely
    dominating: 1/61 versus 1/62 is a small step, not a cliff.
    """
    points: Dict[int, float] = {}
    for ranked in ranked_lists:
        for position, (chunk_index, _score) in enumerate(ranked, start=1):
            points[chunk_index] = points.get(chunk_index, 0.0) + 1.0 / (k + position)
    return sorted(points.items(), key=lambda pair: pair[1], reverse=True)


# --------------------------------------------------------------------------
# Putting the three parts together
# --------------------------------------------------------------------------

@dataclass
class SearchResult:
    """One retrieved chunk, with a record of how each search ranked it."""

    chunk: Chunk
    score: float                    # final score in the chosen mode
    keyword_rank: Optional[int]     # position in the keyword list (1 = best)
    embedding_rank: Optional[int]   # position in the embedding list
    similarity: Optional[float]     # cosine similarity to the question


class HybridSearcher:
    """Builds both indexes over the same chunks and searches them together."""

    # How many results to take from each search before merging.
    #
    # This must stay SMALL COMPARED WITH THE NUMBER OF CHUNKS. The merge
    # rewards chunks that appear in both lists, which is only meaningful if
    # getting into a list is hard. The sample documents make just 48 chunks;
    # with 20 candidates per search, almost every chunk was in both lists,
    # and a chunk ranked 1st by one search but missing from the other lost to
    # chunks that were mediocre in both. On the test set that made hybrid
    # WORSE than embedding search alone (right chunk in the top 5 for 29 of
    # 34 questions, versus 32). With 5 candidates it is 34 of 34.
    #
    # On a real collection with thousands of chunks, 20 to 50 is typical.
    CANDIDATES = 5

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        texts = [chunk.search_text for chunk in self.chunks]
        self.keyword_index = KeywordIndex(texts)
        self.embedding_index = EmbeddingIndex(texts)

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> List[SearchResult]:
        """
        Return the top_k chunks for a question.

        mode is "hybrid" (the default), "keyword" or "embedding". The
        single-search modes exist so evaluate.py can measure whether hybrid
        really is better than either search alone.
        """
        keyword_hits = self.keyword_index.search(query, self.CANDIDATES)
        embedding_hits = self.embedding_index.search(query, self.CANDIDATES)

        if mode == "keyword":
            ranked = keyword_hits
        elif mode == "embedding":
            ranked = embedding_hits
        elif mode == "hybrid":
            ranked = reciprocal_rank_fusion([keyword_hits, embedding_hits])
        else:
            raise ValueError(f"Unknown search mode: {mode}")

        # Look-up tables so each result can report how each search saw it.
        keyword_rank = {i: pos for pos, (i, _) in enumerate(keyword_hits, start=1)}
        embedding_rank = {i: pos for pos, (i, _) in enumerate(embedding_hits, start=1)}
        similarity = dict(embedding_hits)

        return [
            SearchResult(
                chunk=self.chunks[index],
                score=score,
                keyword_rank=keyword_rank.get(index),
                embedding_rank=embedding_rank.get(index),
                similarity=similarity.get(index),
            )
            for index, score in ranked[:top_k]
        ]
