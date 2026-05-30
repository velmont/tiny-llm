from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[가-힣]+")


@dataclass(frozen=True)
class FAQItem:
    question: str
    answer: str


@dataclass(frozen=True)
class FAQMatch:
    item: FAQItem
    score: float


def normalize_text(text: str) -> str:
    tokens = tokenize(text)
    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_PATTERN.finditer(text)]


def load_faq(path: str) -> list[FAQItem]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("FAQ file must contain a JSON array")

    items: list[FAQItem] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"FAQ entry {index} must be an object")
        question = entry.get("question")
        answer = entry.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"FAQ entry {index} must have a non-empty question")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"FAQ entry {index} must have a non-empty answer")
        items.append(FAQItem(question=question, answer=answer))

    if not items:
        raise ValueError("FAQ file must contain at least one entry")
    return items


class FAQSearch:
    def __init__(self, items: list[FAQItem]) -> None:
        if not items:
            raise ValueError("items must contain at least one FAQ item")
        self.items = items

    def search(self, query: str) -> FAQMatch:
        if not query.strip():
            raise ValueError("query must not be empty")

        best: Optional[FAQMatch] = None
        for item in self.items:
            score = self._score(query, item.question)
            if best is None or score > best.score:
                best = FAQMatch(item=item, score=score)

        assert best is not None
        return best

    def answer(self, query: str, *, min_score: float = 0.15) -> Optional[FAQMatch]:
        match = self.search(query)
        if match.score < min_score:
            return None
        return match

    def _score(self, query: str, question: str) -> float:
        normalized_query = normalize_text(query)
        normalized_question = normalize_text(question)
        if not normalized_query or not normalized_question:
            return 0.0
        if normalized_query == normalized_question:
            return 3.0

        score = 0.0
        if normalized_query in normalized_question or normalized_question in normalized_query:
            score += 1.0

        query_tokens = set(tokenize(query))
        question_tokens = set(tokenize(question))
        overlap = query_tokens & question_tokens
        union = query_tokens | question_tokens
        if union:
            score += len(overlap) / len(union)

        return score

