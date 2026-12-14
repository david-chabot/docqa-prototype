"""
Ask a question about the documents from the command line.

    python ask.py "How much holiday do I get?"
    python ask.py "What is form HR-207 for?" --show-search
    python ask.py                               (keeps asking until you press Enter on an empty line)
    python ask.py "..." --llm ollama:llama3.2   (have a free local LLM write the answer)
"""
from __future__ import annotations

import argparse
from typing import List

from docqa import DocQA
from docqa.search import SearchResult


def print_search_details(results: List[SearchResult]) -> None:
    """Show how each search ranked the chunks that made the final list."""
    print("\nSearch results (after merging the keyword and embedding lists):")
    print(f"  {'#':>2}  {'keyword':>7}  {'embedding':>9}  {'similarity':>10}  source")
    for position, result in enumerate(results, start=1):
        keyword = result.keyword_rank if result.keyword_rank else "-"
        embedding = result.embedding_rank if result.embedding_rank else "-"
        similarity = f"{result.similarity:.2f}" if result.similarity is not None else "-"
        print(
            f"  {position:>2}  {keyword:>7}  {embedding:>9}  {similarity:>10}  "
            f"{result.chunk.citation}"
        )
    print("  (keyword / embedding = this chunk's position in each separate list; - = not in it)")


def answer_and_print(qa: DocQA, question: str, show_search: bool, mode: str) -> None:
    answer, results = qa.ask(question, mode=mode)

    print(f"\nQ: {question}")
    print(f"A: {answer.text}")
    for warning in answer.warnings:
        print(f"   WARNING: {warning}")

    if answer.sources:
        print("\nSources:")
        for number, chunk in answer.sources:
            print(f"  [{number}] {chunk.citation}")
            print(f"      {chunk.link}")
    print(f"\n(answer written by: {answer.written_by})")

    if show_search:
        print_search_details(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about a folder of documents.")
    parser.add_argument("question", nargs="?", help="the question; omit to be prompted")
    parser.add_argument("--docs", default="docs", help="folder of documents (default: docs)")
    parser.add_argument("--llm", default=None, help="e.g. ollama:llama3.2; omit to run without an LLM")
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "keyword", "embedding"])
    parser.add_argument("--show-search", action="store_true", help="show how the chunks were ranked")
    args = parser.parse_args()

    print("Loading documents and building the search indexes...")
    qa = DocQA(docs_dir=args.docs, llm_spec=args.llm)
    print(f"Ready: {len(qa.chunks)} chunks indexed.")

    if args.question:
        answer_and_print(qa, args.question, args.show_search, args.mode)
        return

    while True:
        question = input("\nYour question (empty line to quit): ").strip()
        if not question:
            break
        answer_and_print(qa, question, args.show_search, args.mode)


if __name__ == "__main__":
    main()
