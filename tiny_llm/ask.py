from __future__ import annotations

import argparse

from tiny_llm.qa import FAQSearch, load_faq


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Answer questions by searching a small FAQ file.")
    parser.add_argument("question", nargs="+", help="question to ask")
    parser.add_argument("--faq-file", default="data/faq.json", help="FAQ JSON file")
    parser.add_argument("--min-score", type=float, default=0.15, help="minimum match score")
    parser.add_argument("--show-source", action="store_true", help="print matched FAQ question")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    question = " ".join(args.question)
    search = FAQSearch(load_faq(args.faq_file))
    match = search.answer(question, min_score=args.min_score)

    if match is None:
        print("I do not know yet. Add this question to the FAQ data first.")
        return

    print(match.item.answer)
    if args.show_source:
        print()
        print(f"matched question: {match.item.question}")
        print(f"score: {match.score:.3f}")


if __name__ == "__main__":
    main()

