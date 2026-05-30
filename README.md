# tiny-llm

A tiny, dependency-free character language model with a small FAQ search helper.

This project is intentionally small. It demonstrates the core language-model loop:

1. Turn text into token ids.
2. Predict the next token from previous tokens.
3. Compute cross-entropy loss.
4. Update parameters with gradient descent.
5. Sample generated text from the learned distribution.

It is not a GPT replacement. It is a readable toy model for learning how next-token language modeling works.

## Run

Train on the sample text and generate from a prompt:

```bash
cd /Users/velmont/RepoGG/tiny-llm
python3 -m tiny_llm.train --text-file data/sample.txt --steps 2000 --prompt "tiny"
```

Save a checkpoint:

```bash
python3 -m tiny_llm.train \
  --text-file data/sample.txt \
  --steps 3000 \
  --save checkpoints/sample.json
```

Generate from a saved checkpoint:

```bash
python3 -m tiny_llm.generate --checkpoint checkpoints/sample.json --prompt "tiny"
```

Ask a question with the FAQ search helper:

```bash
python3 -m tiny_llm.ask "RAG가 뭐야?"
```

Show which FAQ entry matched:

```bash
python3 -m tiny_llm.ask "RAG가 뭐야?" --show-source
```

## Test

```bash
cd /Users/velmont/RepoGG/tiny-llm
python3 -m unittest discover -s tests
```

## Files

- `tiny_llm/tokenizer.py`: character tokenizer
- `tiny_llm/model.py`: trainable next-token model
- `tiny_llm/train.py`: training CLI
- `tiny_llm/generate.py`: checkpoint generation CLI
- `tiny_llm/qa.py`: FAQ search helper
- `tiny_llm/ask.py`: FAQ question-answering CLI
- `data/faq.json`: sample FAQ knowledge base
- `tests/`: regression tests
