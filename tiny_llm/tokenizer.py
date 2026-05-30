from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CharTokenizer:
    """Maps characters to token ids and back."""

    vocab: list[str]
    _stoi: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.vocab:
            raise ValueError("vocab must contain at least one character")
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("vocab must not contain duplicate characters")
        object.__setattr__(self, "_stoi", {ch: idx for idx, ch in enumerate(self.vocab)})

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("text must not be empty")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        unknown = sorted({ch for ch in text if ch not in self._stoi})
        if unknown:
            joined = "".join(repr(ch) for ch in unknown)
            raise ValueError(f"text contains unknown character(s): {joined}")
        return [self._stoi[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        chars: list[str] = []
        for token_id in token_ids:
            if token_id < 0 or token_id >= len(self.vocab):
                raise ValueError(f"token id out of range: {token_id}")
            chars.append(self.vocab[token_id])
        return "".join(chars)

    def to_dict(self) -> dict[str, list[str]]:
        return {"vocab": self.vocab}

    @classmethod
    def from_dict(cls, payload: dict[str, list[str]]) -> "CharTokenizer":
        return cls(payload["vocab"])

