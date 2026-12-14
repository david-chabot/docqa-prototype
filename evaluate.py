"""
Measure how well the system does on the test questions in tests/questions.json.

    python evaluate.py                          (free: no LLM needed)
    python evaluate.py --llm ollama:llama3.2    (also grade LLM-written answers)

Two things are measured separately, because they fail for different reasons:

  PART 1 - RETRIEVAL: did the search find the right chunk? Each test question
  names the document and section that holds its answer. We check whether
  that chunk is the top result, or in the top 3, or in the top 5 - for
  keyword search alone, embedding search alone, and the hybrid of both.

  PART 2 - ANSWERS: is the final answer right, and does it cite the right
  source? For questions the documents cannot answer, the right behaviour is
  to say "not found".
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from docqa import DocQA
from docqa.chunk import Chunk

MODES = ["keyword", "embedding", "hybrid"]
CUTOFFS = [1, 3, 5]


def is_expected_chunk(chunk: Chunk, test: dict) -> bool:
    """Is this chunk the one the test question says holds the answer?"""
    return Path(chunk.file).name == test["file"] and chunk.section == test["section"]


def evaluate_retrieval(qa: DocQA, tests: List[dict]) -> None:
    answerable = [t for t in tests if t["type"] != "unanswerable"]

    # hits[mode][type][cutoff] = number of questions where the right chunk
    # was within the top `cutoff` results.
    hits: Dict[str, Dict[str, Dict[int, int]]] = {
        mode: defaultdict(lambda: defaultdict(int)) for mode in MODES
    }
    counts: Dict[str, int] = defaultdict(int)
    misses: List[str] = []

    for test in answerable:
        counts[test["type"]] += 1
        counts["all"] += 1
        for mode in MODES:
            results = qa.searcher.search(test["question"], top_k=max(CUTOFFS), mode=mode)
            # Position of the right chunk in the results (None if absent).
            position = next(
                (i for i, r in enumerate(results, start=1) if is_expected_chunk(r.chunk, test)),
                None,
            )
            for cutoff in CUTOFFS:
                if position is not None and position <= cutoff:
                    hits[mode][test["type"]][cutoff] += 1
                    hits[mode]["all"][cutoff] += 1
            if mode == "hybrid" and position != 1:
                where = f"at position {position}" if position else "not in the top 5"
                misses.append(f"  {test['question']}  ->  right chunk {where}")

    print("PART 1 - RETRIEVAL: how often was the right chunk found?")
    print(f"  ({counts['all']} answerable questions: {counts['exact']} about an exact code, "
          f"{counts['paraphrase']} worded differently from the document, {counts['plain']} plain)\n")
    header = "  " + "search".ljust(11) + "questions".ljust(12) + "".join(f"top {c}".rjust(9) for c in CUTOFFS)
    print(header)
    for mode in MODES:
        for kind in ["all", "exact", "paraphrase", "plain"]:
            cells = "".join(
                f"{hits[mode][kind][c]}/{counts[kind]}".rjust(9) for c in CUTOFFS
            )
            print("  " + (mode if kind == "all" else "").ljust(11) + kind.ljust(12) + cells)
        print()

    if misses:
        print("  Hybrid search did not put the right chunk first for:")
        print("\n".join(misses))
    else:
        print("  Hybrid search put the right chunk first for every question.")


def evaluate_answers(qa: DocQA, tests: List[dict]) -> None:
    correct = 0
    refused_correctly = 0
    answerable_total = sum(1 for t in tests if t["type"] != "unanswerable")
    unanswerable_total = len(tests) - answerable_total
    problems: List[str] = []

    for test in tests:
        answer, _results = qa.ask(test["question"])

        if test["type"] == "unanswerable":
            if not answer.found:
                refused_correctly += 1
            else:
                problems.append(f"  {test['question']}\n      should be 'not found' but got: {answer.text}")
            continue

        # An answer counts as correct only if it contains the expected facts
        # AND one of the sources it cites is the right section.
        has_facts = all(fact.lower() in answer.text.lower() for fact in test["answer_contains"])
        cites_right_source = any(is_expected_chunk(chunk, test) for _n, chunk in answer.sources)
        if answer.found and has_facts and cites_right_source:
            correct += 1
        else:
            reason = (
                "said 'not found'" if not answer.found
                else "cited the wrong source" if not cites_right_source
                else f"missing expected text {test['answer_contains']}"
            )
            problems.append(f"  {test['question']}\n      {reason}: {answer.text}")

    writer = f"an LLM ({qa.llm_name})" if qa.llm else "no LLM (quoting the closest passage)"
    print(f"\nPART 2 - ANSWERS, written by {writer}")
    print(f"  Right answer with the right source:        {correct}/{answerable_total}")
    print(f"  Said 'not found' when there was no answer: {refused_correctly}/{unanswerable_total}")
    if problems:
        print("\n  Problems:")
        print("\n".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the system on the test questions.")
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--questions", default="tests/questions.json")
    parser.add_argument("--llm", default=None, help="e.g. ollama:llama3.2; omit to run without an LLM")
    args = parser.parse_args()

    tests = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    qa = DocQA(docs_dir=args.docs, llm_spec=args.llm)
    print(f"{len(qa.chunks)} chunks indexed, {len(tests)} test questions.\n")

    evaluate_retrieval(qa, tests)
    evaluate_answers(qa, tests)


if __name__ == "__main__":
    main()
