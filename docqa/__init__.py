"""docqa: a small prototype that answers questions from a folder of documents."""
from .pipeline import DocQA, load_chunks

__all__ = ["DocQA", "load_chunks"]
