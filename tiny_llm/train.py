from __future__ import annotations

import argparse
from pathlib import Path

from tiny_llm.model import TinyLLM, save_checkpoint
from tiny_llm.tokenizer import CharTokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a tiny character language model.")
    parser.add_argument("--text-file", default="data/sample.txt", help="training text file")
    parser.add_argument("--steps", type=int, default=1000, help="number of SGD steps")
    parser.add_argument("--batch-size", type=int, default=16, help="samples per step")
    parser.add_argument("--learning-rate", type=float, default=0.2, help="SGD learning rate")
    parser.add_argument("--block-size", type=int, default=12, help="context length")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--prompt", default="tiny", help="prompt used after training")
    parser.add_argument("--max-new-tokens", type=int, default=120, help="tokens to sample")
    parser.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    parser.add_argument("--top-k", type=int, default=8, help="sample from top k tokens")
    parser.add_argument("--save", help="optional checkpoint path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    text = Path(args.text_file).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    token_ids = tokenizer.encode(text)

    model = TinyLLM(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        seed=args.seed,
    )
    losses = model.fit(
        token_ids,
        steps=args.steps,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    print(f"vocab size: {tokenizer.vocab_size}")
    print(f"final loss: {losses[-1]:.4f}")
    print()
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

    if args.save:
        save_checkpoint(args.save, tokenizer, model)
        print()
        print(f"saved checkpoint: {args.save}")


if __name__ == "__main__":
    main()

