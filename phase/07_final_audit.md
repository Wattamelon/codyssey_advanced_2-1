# Phase 07 - 최종 요구사항 감사와 제출 준비

이 단계는 새 기능을 크게 추가하는 단계가 아니라, 원 미션의 필수 요구사항과 현재 저장소를 하나씩 대조해 실제로 제출 가능한 상태로 만드는 최종 감사다. 문서만 검토하지 말고 코드와 결과물을 실행하여 발견한 문제를 수정해 줘.

## 1. 요구사항 체크리스트 감사

다음을 파일과 실행 결과로 각각 확인한다.

- `src/linear_algebra.py`: 회전/스케일/전단, determinant-면적 오차 1% 이내, Power Iteration 오차 5% 이내, SVD k=10/50/100 비교
- `src/calculus.py`: 중심차분, `x=3` 오차 `1e-4` 이내, 등고선과 gradient 화살표
- `notebooks/backprop_derivation.ipynb`: 순전파/역전파 전체 수식, 고정 숫자 예제, 모든 shape, 4자리 검증
- `src/optimizer.py`: Vanilla GD, Momentum(beta=0.9), sphere와 ellipse 경로, 100회/반경 0.1, 큰 학습률 거동
- `notebooks/probability_loss.ipynb`: 정규 PDF 2종, Bernoulli PMF 2종, 안정적 Softmax와 `1e-6`, Gaussian/Bernoulli/Categorical MLE 유도
- 루트 `README.md`: 개요, 설치/실행, 결과 요약과 이미지
- `requirements.txt`: 실제 필요한 허용 라이브러리와 버전
- 모든 공개 함수/클래스의 Docstring, 핵심 수식 주석/Markdown, seed 42, `outputs/*.png`
- 금지 라이브러리와 자동 미분을 사용하지 않았는지 전체 검색

## 2. 정합성 검사

- README와 노트북에 적힌 숫자가 현재 실행 결과와 일치하는지 확인한다.
- 출력 파일명과 README 이미지 링크가 일치하는지 확인한다.
- shape 표기, 행렬 곱 방향, 분산/표준편차 표기가 일관적인지 확인한다.
- notebook 파일이 유효 JSON이고 코드 셀에 실패할 assertion이나 오래된 출력이 없는지 확인한다.
- 사용자 파일과 원본 PDF, `phase/` 프롬프트 문서는 수정하거나 삭제하지 않는다.

## 3. 클린 재현 검증

캐시를 지우는 파괴적 작업은 하지 말고 다음을 실행한다.

```bash
python -m unittest discover -s tests -v
python -m compileall src scripts tests
python scripts/generate_outputs.py
```

가능한 범위에서 노트북 코드도 위에서 아래로 검증한다. 새 의존성을 임의로 추가하지 않는다.

## 4. 최종 체크리스트 문서

- `MISSION_CHECKLIST.md`를 만들어 각 필수 요구사항을 `[x]` 체크박스와 해당 구현 파일/산출물 경로에 연결한다.
- 실제로 확인하지 못한 항목을 거짓으로 `[x]` 처리하지 않는다. 미확인 사항은 `[ ]`와 이유, 사용자가 실행할 명령을 적는다.
- 보너스 과제는 필수 체크리스트와 분리한다.

## 완료 보고

마지막 답변은 다음만 명확하게 보고한다.

- 수정한 문제
- 테스트 개수와 통과/실패 결과
- 생성 확인한 필수 산출물
- 미확인 또는 수동 확인이 필요한 항목
- GitHub 제출 전에 사용자가 할 마지막 작업(원격 저장소 생성, commit/push, URL 제출 등)

