import json
import tempfile
import unittest
from pathlib import Path

from tiny_llm.qa import FAQItem, FAQSearch, load_faq, tokenize


class FAQSearchTest(unittest.TestCase):
    def test_tokenize_handles_english_and_korean(self) -> None:
        self.assertEqual(tokenize("RAG가 뭐야?"), ["rag", "가", "뭐야"])

    def test_search_returns_best_matching_answer(self) -> None:
        search = FAQSearch(
            [
                FAQItem(question="RAG는 뭐야?", answer="retrieval answer"),
                FAQItem(question="테스트는 어떻게 해?", answer="test answer"),
            ]
        )

        match = search.answer("RAG가 뭐야?")

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.item.answer, "retrieval answer")

    def test_answer_returns_none_below_min_score(self) -> None:
        search = FAQSearch([FAQItem(question="RAG는 뭐야?", answer="retrieval answer")])

        self.assertIsNone(search.answer("완전히 다른 질문", min_score=0.6))

    def test_load_faq_validates_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "faq.json"
            path.write_text(json.dumps([{"question": "Q?", "answer": "A"}]), encoding="utf-8")

            self.assertEqual(load_faq(str(path)), [FAQItem(question="Q?", answer="A")])

    def test_load_faq_rejects_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "faq.json"
            path.write_text("[]", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "at least one"):
                load_faq(str(path))


if __name__ == "__main__":
    unittest.main()

