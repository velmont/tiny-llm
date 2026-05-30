import unittest

from tiny_llm.tokenizer import CharTokenizer


class CharTokenizerTest(unittest.TestCase):
    def test_encode_decode_round_trip(self) -> None:
        tokenizer = CharTokenizer.from_text("hello")
        encoded = tokenizer.encode("hello")

        self.assertEqual(tokenizer.decode(encoded), "hello")

    def test_unknown_character_raises(self) -> None:
        tokenizer = CharTokenizer.from_text("abc")

        with self.assertRaisesRegex(ValueError, "unknown"):
            tokenizer.encode("abcd")

    def test_decode_out_of_range_raises(self) -> None:
        tokenizer = CharTokenizer.from_text("abc")

        with self.assertRaisesRegex(ValueError, "out of range"):
            tokenizer.decode([99])


if __name__ == "__main__":
    unittest.main()

