# Tiny LLM 구현 계획

## 구현 방향

현재 로컬 Python 환경에는 `torch`와 `numpy`가 없으므로, 별도 dependency 없이 실행 가능한 character-level next-token language model과 FAQ 검색형 QA를 구현한다.

model은 Transformer가 아니라 positional log-linear language model로 만든다. 각 context position과 input token에 대응하는 logit table을 더하고, vocabulary-wide bias를 더한 뒤 softmax로 다음 character 확률을 계산한다.

질문 답변은 model generation으로 해결하지 않는다. 대신 `data/faq.json`의 question을 사용자 질문과 비교하고, exact/contains/token-overlap 점수로 가장 관련 있는 답변을 반환한다.

## 단계

1. Project skeleton을 구성한다.
   - `tiny_llm/` package
   - `tests/`
   - `data/sample.txt`
   - `README.md`

2. Tokenizer를 구현한다.
   - training text에서 character vocabulary를 만든다.
   - text를 token id list로 encode한다.
   - token id list를 text로 decode한다.
   - unknown character와 out-of-range token id를 명시적으로 실패시킨다.

3. Model을 구현한다.
   - `logits(context)`로 다음 token logit을 계산한다.
   - `predict_proba(context)`로 softmax 확률을 계산한다.
   - `train_step(context, target)`에서 cross-entropy gradient를 반영한다.
   - `fit(token_ids)`로 반복 학습을 수행한다.
   - `generate_ids`와 `generate_text`로 sampling을 수행한다.

4. CLI를 구현한다.
   - `python3 -m tiny_llm.train`에서 학습, 생성, checkpoint 저장을 수행한다.
   - `python3 -m tiny_llm.generate`에서 checkpoint를 로드해 생성한다.
   - `python3 -m tiny_llm.ask`에서 FAQ 검색형 QA를 수행한다.

5. FAQ 검색형 QA를 구현한다.
   - `data/faq.json`에 sample FAQ knowledge base를 둔다.
   - `FAQSearch`에서 사용자 질문과 FAQ question의 match score를 계산한다.
   - score가 낮으면 답변하지 않고 fallback message를 출력한다.
   - `--show-source`로 매칭된 FAQ question과 score를 출력한다.

6. Test를 작성한다.
   - tokenizer encode/decode round trip
   - unknown character error
   - out-of-range token id error
   - repeated pattern에 대한 loss 감소
   - seed 기반 deterministic generation
   - checkpoint save/load round trip
   - FAQ matching
   - low-score fallback
   - FAQ file validation

7. PR 준비를 완료한다.
   - `main`에는 초기 base commit을 둔다.
   - `codex/tiny-llm` branch에 구현과 문서를 올린다.
   - PR은 ready 상태로 생성한다.

## 검증

- Unit test: `python3 -m unittest discover -s tests`
- CLI smoke test: `python3 -m tiny_llm.train --text-file data/sample.txt --steps 100 --batch-size 8 --prompt tiny --max-new-tokens 20`
- FAQ smoke test: `python3 -m tiny_llm.ask "RAG가 뭐야?" --show-source`
- Documentation check: `rg --files | rg '(^|/)(requirements|REQUIREMENTS)\\.md$'`
- Documentation check: `rg --files | rg '(^|/)(plan|PLAN)\\.md$'`

## 리스크

- 이 model은 Transformer가 아니므로 실제 LLM 품질을 기대할 수 없다.
- character-level tokenizer라 긴 문맥이나 자연스러운 단어 생성에는 한계가 있다.
- dependency-free 구현을 우선했기 때문에 수치 성능과 확장성은 제한적이다.
- FAQ 검색형 QA는 FAQ에 없는 지식을 생성하지 못한다.
