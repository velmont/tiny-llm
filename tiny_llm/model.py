from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

from tiny_llm.tokenizer import CharTokenizer


def _softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    scaled = [value / temperature for value in logits]
    max_logit = max(scaled)
    exp_values = [math.exp(value - max_logit) for value in scaled]
    total = sum(exp_values)
    return [value / total for value in exp_values]


def _sample(probs: list[float], rng: random.Random) -> int:
    threshold = rng.random()
    cumulative = 0.0
    for idx, prob in enumerate(probs):
        cumulative += prob
        if threshold <= cumulative:
            return idx
    return len(probs) - 1


def _apply_top_k(probs: list[float], top_k: Optional[int]) -> list[float]:
    if top_k is None:
        return probs
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if top_k >= len(probs):
        return probs

    cutoff = sorted(probs, reverse=True)[top_k - 1]
    filtered = [prob if prob >= cutoff else 0.0 for prob in probs]
    total = sum(filtered)
    return [prob / total for prob in filtered]


@dataclass
class TinyLLM:
    """A small trainable next-character language model.

    The model is a positional log-linear LM. For each token in the context,
    it adds that token's position-specific logits to a vocabulary-wide bias,
    then applies softmax to predict the next token.
    """

    vocab_size: int
    block_size: int = 8
    seed: int = 0
    bias: Optional[list[float]] = None
    context_logits: Optional[list[list[list[float]]]] = None

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be greater than zero")
        if self.block_size <= 0:
            raise ValueError("block_size must be greater than zero")
        if self.bias is None or self.context_logits is None:
            rng = random.Random(self.seed)
            self.bias = [0.0 for _ in range(self.vocab_size)]
            self.context_logits = [
                [
                    [rng.uniform(-0.01, 0.01) for _ in range(self.vocab_size)]
                    for _ in range(self.vocab_size)
                ]
                for _ in range(self.block_size)
            ]
        self._validate_shape()

    def _validate_shape(self) -> None:
        assert self.bias is not None
        assert self.context_logits is not None
        if len(self.bias) != self.vocab_size:
            raise ValueError("bias length must match vocab_size")
        if len(self.context_logits) != self.block_size:
            raise ValueError("context_logits length must match block_size")
        for position_table in self.context_logits:
            if len(position_table) != self.vocab_size:
                raise ValueError("each position table must have vocab_size rows")
            for row in position_table:
                if len(row) != self.vocab_size:
                    raise ValueError("each context row must have vocab_size columns")

    def logits(self, context: list[int]) -> list[float]:
        assert self.bias is not None
        assert self.context_logits is not None
        active_context = context[-self.block_size :]
        start_position = self.block_size - len(active_context)
        output = self.bias[:]

        for offset, token_id in enumerate(active_context):
            self._validate_token_id(token_id)
            position = start_position + offset
            row = self.context_logits[position][token_id]
            for out_id, value in enumerate(row):
                output[out_id] += value

        return output

    def predict_proba(
        self,
        context: list[int],
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> list[float]:
        probs = _softmax(self.logits(context), temperature)
        return _apply_top_k(probs, top_k)

    def loss(self, context: list[int], target: int) -> float:
        self._validate_token_id(target)
        probs = self.predict_proba(context)
        return -math.log(probs[target] + 1e-12)

    def train_step(self, context: list[int], target: int, learning_rate: float) -> float:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero")
        self._validate_token_id(target)
        assert self.bias is not None
        assert self.context_logits is not None

        active_context = context[-self.block_size :]
        start_position = self.block_size - len(active_context)
        probs = self.predict_proba(active_context)
        loss = -math.log(probs[target] + 1e-12)

        gradient = probs[:]
        gradient[target] -= 1.0
        scale = 1.0 / (len(active_context) + 1)

        for out_id, grad in enumerate(gradient):
            self.bias[out_id] -= learning_rate * grad * scale

        for offset, token_id in enumerate(active_context):
            self._validate_token_id(token_id)
            position = start_position + offset
            row = self.context_logits[position][token_id]
            for out_id, grad in enumerate(gradient):
                row[out_id] -= learning_rate * grad * scale

        return loss

    def fit(
        self,
        token_ids: list[int],
        *,
        steps: int,
        learning_rate: float = 0.2,
        batch_size: int = 16,
        seed: int = 0,
    ) -> list[float]:
        if len(token_ids) < 2:
            raise ValueError("at least two tokens are required for training")
        if steps <= 0:
            raise ValueError("steps must be greater than zero")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        rng = random.Random(seed)
        losses: list[float] = []

        for _ in range(steps):
            total_loss = 0.0
            for _ in range(batch_size):
                target_index = rng.randrange(1, len(token_ids))
                context = token_ids[max(0, target_index - self.block_size) : target_index]
                target = token_ids[target_index]
                total_loss += self.train_step(context, target, learning_rate)
            losses.append(total_loss / batch_size)

        return losses

    def generate_ids(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: Optional[int] = 8,
        seed: Optional[int] = None,
    ) -> list[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be zero or greater")
        rng = random.Random(seed)
        output = prompt_ids[:]

        for _ in range(max_new_tokens):
            probs = self.predict_proba(output[-self.block_size :], temperature, top_k)
            output.append(_sample(probs, rng))

        return output

    def generate_text(
        self,
        tokenizer: CharTokenizer,
        prompt: str,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: Optional[int] = 8,
        seed: Optional[int] = None,
    ) -> str:
        prompt_ids = tokenizer.encode(prompt)
        generated = self.generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        )
        return tokenizer.decode(generated)

    def to_dict(self) -> dict[str, object]:
        return {
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "seed": self.seed,
            "bias": self.bias,
            "context_logits": self.context_logits,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "TinyLLM":
        return cls(
            vocab_size=int(payload["vocab_size"]),
            block_size=int(payload["block_size"]),
            seed=int(payload.get("seed", 0)),
            bias=_float_list(payload["bias"]),
            context_logits=_float_cube(payload["context_logits"]),
        )

    def _validate_token_id(self, token_id: int) -> None:
        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError(f"token id out of range: {token_id}")


def _float_list(value: object) -> list[float]:
    if not isinstance(value, list):
        raise TypeError("expected list")
    return [float(item) for item in value]


def _float_cube(value: object) -> list[list[list[float]]]:
    if not isinstance(value, list):
        raise TypeError("expected list")
    return [[_float_list(row) for row in table] for table in value]


def save_checkpoint(path: Union[str, Path], tokenizer: CharTokenizer, model: TinyLLM) -> None:
    payload = {
        "tokenizer": tokenizer.to_dict(),
        "model": model.to_dict(),
    }
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(path: Union[str, Path]) -> tuple[CharTokenizer, TinyLLM]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tokenizer = CharTokenizer.from_dict(payload["tokenizer"])
    model = TinyLLM.from_dict(payload["model"])
    return tokenizer, model


def iter_windows(token_ids: list[int], block_size: int) -> Iterable[tuple[list[int], int]]:
    for target_index in range(1, len(token_ids)):
        start = max(0, target_index - block_size)
        yield token_ids[start:target_index], token_ids[target_index]
