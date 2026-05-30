from __future__ import annotations

import argparse

from tiny_llm.model import load_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text from a tiny-llm checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="checkpoint JSON path")
    parser.add_argument("--prompt", required=True, help="generation prompt")
    parser.add_argument("--max-new-tokens", type=int, default=120, help="tokens to sample")
    parser.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    parser.add_argument("--top-k", type=int, default=8, help="sample from top k tokens")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer, model = load_checkpoint(args.checkpoint)
    print(
        model.generate_text(
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()

