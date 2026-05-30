import tempfile
import unittest
from pathlib import Path

from tiny_llm.model import TinyLLM, load_checkpoint, save_checkpoint
from tiny_llm.tokenizer import CharTokenizer


class TinyLLMTest(unittest.TestCase):
    def test_train_step_reduces_loss_for_repeated_pattern(self) -> None:
        tokenizer = CharTokenizer.from_text("abababab")
        model = TinyLLM(vocab_size=tokenizer.vocab_size, block_size=2, seed=1)
        context = tokenizer.encode("a")
        target = tokenizer.encode("b")[0]

        before = model.loss(context, target)
        for _ in range(120):
            model.train_step(context, target, learning_rate=0.3)
        after = model.loss(context, target)

        self.assertLess(after, before)

    def test_fit_and_generate_are_deterministic_with_seed(self) -> None:
        tokenizer = CharTokenizer.from_text("tiny tiny tiny")
        token_ids = tokenizer.encode("tiny tiny tiny")
        model = TinyLLM(vocab_size=tokenizer.vocab_size, block_size=4, seed=2)
        model.fit(token_ids, steps=20, batch_size=4, seed=3)

        first = model.generate_text(tokenizer, "t", max_new_tokens=12, seed=4)
        second = model.generate_text(tokenizer, "t", max_new_tokens=12, seed=4)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 13)

    def test_checkpoint_round_trip(self) -> None:
        tokenizer = CharTokenizer.from_text("hello")
        model = TinyLLM(vocab_size=tokenizer.vocab_size, block_size=3, seed=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.json"
            save_checkpoint(path, tokenizer, model)
            loaded_tokenizer, loaded_model = load_checkpoint(path)

        self.assertEqual(loaded_tokenizer.vocab, tokenizer.vocab)
        self.assertEqual(loaded_model.to_dict(), model.to_dict())


if __name__ == "__main__":
    unittest.main()

