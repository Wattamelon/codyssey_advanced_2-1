# Phase 05 - 확률 분포와 손실 함수의 수학적 기반

기존 프로젝트를 먼저 점검하고 확률/통계 노트북과 재사용 가능한 NumPy 구현을 완성해 줘. 노트북은 수식 설명, 실행 코드, 실제 Figure를 모두 포함해야 한다.

## 대상 파일

- `notebooks/probability_loss.ipynb`
- `src/probability.py`
- `tests/test_probability.py`
- `outputs/probability_distributions.png`
- 필요하면 손실/MLE 관계를 보여 주는 추가 PNG

## 구현 요구사항

### NumPy 함수

- 정규분포 PDF를 수식 그대로 구현한다.
- 베르누이 PMF를 구현한다.
- overflow를 피하도록 max-shift를 적용한 수치적으로 안정적인 Softmax를 구현한다.
- 입력값과 확률 파라미터 범위를 검증한다.
- Softmax 출력 합과 1.0의 차이가 `1e-6` 이내인지 확인한다.

### 분포 시각화

- `N(0,1)`과 `N(2,0.5)`의 PDF를 하나의 Figure에서 비교한다. 두 번째 인자 `0.5`를 **표준편차**로 정의했다고 라벨과 노트북에 명시한다.
- `B(0.3)`과 `B(0.7)`의 PMF를 하나의 Figure에서 나란한 막대로 비교한다.
- PDF/PMF 비교를 읽기 좋은 subplot Figure로 만들어 `outputs/probability_distributions.png`에 저장한다.

### 노트북의 수식 유도

Markdown으로 상수항을 생략하는 이유까지 단계별로 설명한다.

1. `y_i = f(x_i) + epsilon_i`, `epsilon_i ~ N(0, sigma^2)` 가정에서 likelihood, log-likelihood, negative log-likelihood를 전개해 고정된 분산에서 MSE 최소화가 Gaussian MLE와 동치임을 유도한다.
2. 이진 분류에서 Bernoulli likelihood를 전개해 Binary Cross-Entropy 최소화가 MLE와 동치임을 유도한다.
3. 다중 분류에서 Categorical likelihood와 one-hot target을 사용해 Cross-Entropy 최소화가 MLE와 동치임을 유도한다.
4. Softmax가 logits를 합 1인 확률 벡터로 바꾸는 이유와 수치 안정성을 설명한다.
5. MSE와 Cross-Entropy가 각각 적절한 데이터 가정에 의존한다는 결론을 쓴다.

노트북 코드 셀은 `src.probability`의 함수를 사용해 분포와 Softmax를 검증하고, 위에서 아래로 실행 가능해야 한다.

## 테스트와 검증

- `unittest`로 PDF의 비음수성/대칭성, Bernoulli PMF 합, extreme logits에서 Softmax 유한성 및 합, 잘못된 파라미터를 테스트한다.
- PNG를 실제 생성하고 비어 있지 않은지 확인한다.
- 노트북 JSON 유효성을 확인한다. 실행 도구가 있으면 전체 실행하고, 없으면 핵심 셀과 assertion을 Python에서 동등하게 검증한다. Jupyter를 `requirements.txt`에 추가하지 않는다.
- 전체 unit test와 compileall을 실행한다.
- 마지막 답변에 Softmax 검증값, Figure, 수식 유도 범위, 테스트 결과를 요약한다.

