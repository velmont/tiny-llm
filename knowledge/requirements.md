# Tiny LLM 요구사항

## 목표

LLM의 핵심 원리인 next-token prediction을 작은 코드로 직접 확인하고, 질문 답변은 간단한 FAQ 검색형 QA로 체험할 수 있는 학습용 toy project를 만든다.

## 요구사항

- R1. 사용자는 별도 ML framework 없이 로컬 Python 환경에서 language model 학습 흐름을 실행할 수 있어야 한다.
- R2. 입력 text는 character token id로 변환되고, 생성 결과는 다시 text로 복원되어야 한다.
- R3. model은 이전 character context를 기반으로 다음 character 확률을 예측하고, cross-entropy loss를 줄이도록 학습되어야 한다.
- R4. 사용자는 CLI로 학습, text 생성, checkpoint 저장, checkpoint 로드를 수행할 수 있어야 한다.
- R5. 구현은 학습용 toy model임을 명확히 하고, production LLM 또는 Transformer 구현으로 오해되지 않아야 한다.
- R6. 핵심 동작은 unit test로 검증되어야 한다.
- R7. 사용자는 미리 작성된 FAQ knowledge base에 대해 질문하고, 가장 관련 있는 답변을 받을 수 있어야 한다.
- R8. FAQ 검색형 QA는 별도 dependency 없이 동작하고, 매칭된 근거 question을 확인할 수 있어야 한다.

## 요구사항에 따른 작업사항

- R1, R3. Python standard library만 사용하는 `TinyLLM`을 구현한다.
- R2. `CharTokenizer`를 구현하여 text와 token id 간 round trip을 지원한다.
- R3. context 기반 logit 계산, softmax probability, loss 계산, gradient update를 구현한다.
- R4. `tiny_llm.train` CLI에서 학습과 checkpoint 저장을 지원하고, `tiny_llm.generate` CLI에서 checkpoint 기반 생성을 지원한다.
- R5. `README.md`에 project 목적, 한계, 실행 방법을 문서화한다.
- R6. tokenizer, training step, deterministic generation, checkpoint round trip test를 추가한다.
- R7, R8. `data/faq.json`, `FAQSearch`, `tiny_llm.ask` CLI를 추가한다.
- R7, R8. FAQ matching, low-score fallback, FAQ file validation test를 추가한다.

## 이번 PR에서 하지 않을 것

- Transformer, attention, subword tokenizer 구현
- embedding 기반 vector search 또는 BM25 구현
- GPU, distributed training, 대규모 dataset 학습 지원
- package publishing, CI workflow 구성

## 완료 기준

- `python3 -m unittest discover -s tests`가 통과한다.
- sample text로 training CLI가 실행되고 text를 생성한다.
- FAQ CLI가 sample FAQ에서 관련 답변을 반환한다.
- PR diff에서 요구사항 문서와 구현 계획 문서를 함께 확인할 수 있다.
