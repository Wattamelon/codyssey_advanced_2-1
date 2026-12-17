# AI 수학 심화 미션 최종 체크리스트

최종 감사일: 2026-12-17

이 문서는 원 미션의 필수 요구사항을 실제 구현, 테스트, 노트북 및 생성 산출물과 연결한다. `[x]`는 로컬에서 코드 실행으로 확인한 항목이며, `[ ]`는 사용자가 별도로 수행해야 하는 항목이다.

## 1. 선형대수

- [x] 단위 원에 회전, `S(2, 0.5)` 스케일링, `Sh(1)` 전단을 적용하고 전후 도형을 비교했다. 구현: [`src/linear_algebra.py`](src/linear_algebra.py), 결과: [`outputs/linear_transformations.png`](outputs/linear_transformations.png)
- [x] Shoelace 공식으로 측정한 면적비와 `abs(det(A))`를 비교했다. 세 변환의 상대 오차는 모두 표시 정밀도에서 `0.000%`로 1% 기준을 통과했다.
- [x] `np.linalg.eig` 없이 Power Iteration과 Rayleigh quotient를 구현했다. 고정 행렬에서 `lambda=4.61803399`, 23회 수렴, 검증 상대 오차 `0.000%`였다. 결과: [`outputs/power_iteration.png`](outputs/power_iteration.png)
- [x] `np.linalg.eig`는 [`validate_power_iteration`](src/linear_algebra.py) 검증 함수에서만 사용했다.
- [x] SVD rank-k 이미지 복원과 저장량 계산을 구현하고 `k=10, 50, 100`을 비교했다. 결과: [`outputs/svd_compression.png`](outputs/svd_compression.png)
- [x] 64x64 이미지의 요청 `k=100`은 `effective k=64`인 full-rank 복원으로 처리하고 Figure에 두 값을 표시했다.
- [x] 합성 grayscale 원본을 seed 42로 재현 가능하게 생성했다. 이미지: [`assets/sample_grayscale.png`](assets/sample_grayscale.png)
- [x] 관련 단위 테스트를 작성하고 통과했다. 테스트: [`tests/test_linear_algebra.py`](tests/test_linear_algebra.py)

## 2. 미적분

- [x] 중심차분 `f'(x) ≈ (f(x+h)-f(x-h))/(2h)`을 구현했다. 구현: [`src/calculus.py`](src/calculus.py)
- [x] `f(x)=x^2`, `x=3`의 결과는 `6.0000000000`, 절대 오차 `3.931e-11`로 `1e-4` 기준을 통과했다.
- [x] 2변수 수치 Gradient와 해석적 Gradient `(2x,2y)`를 검증했다. 오차는 `6.921e-11`이었다.
- [x] `f(x,y)=x^2+y^2`의 등고선, 여러 지점의 정규화 Gradient 화살표, 원점 영벡터 처리를 구현했다. 결과: [`outputs/calculus_gradient.png`](outputs/calculus_gradient.png)
- [x] Gradient와 등고선 접선의 내적이 0이라는 수직 관계를 Figure에 명시했다.
- [x] 관련 단위 테스트를 작성하고 통과했다. 테스트: [`tests/test_calculus.py`](tests/test_calculus.py)

## 3. 2층 신경망 역전파

- [x] 입력 2개, 은닉 2개, 출력 1개 구조와 `z1 = W1 @ x + b1` convention을 사용했다. 노트북: [`notebooks/backprop_derivation.ipynb`](notebooks/backprop_derivation.ipynb)
- [x] 고정 `x`, `W1`, `b1`, `W2`, `b2`, Sigmoid, BCE, `y_true=1`의 순전파를 손계산했다.
- [x] `z1`, `a1`, `z2`, `y_pred`, loss의 값과 shape를 모두 기록했다.
- [x] `dL/dy_pred`, `dL/dz2`, `dL/dW2`, `dL/db2`, `dL/da1`, `dL/dz1`, `dL/dW1`, `dL/db1`을 연쇄 법칙으로 단계별 유도하고 shape를 표시했다.
- [x] 손계산 체크포인트와 NumPy 결과가 소수점 4자리까지 일치했다.
- [x] 유한차분 gradient check 최대 절대 오차는 `W1=1.036e-10`, `W2=8.629e-11`로 통과했다.
- [x] 참고 예시의 `dL/dz1` 두 번째 원소 `-0.0513` 대신, 연쇄 법칙·NumPy·유한차분이 일치하는 `-0.0517`을 사용하고 차이를 문서화했다.
- [x] 재사용 가능한 NumPy 구현과 테스트를 제공했다. 구현: [`src/backprop.py`](src/backprop.py), 테스트: [`tests/test_backprop.py`](tests/test_backprop.py)
- [x] 노트북의 전체 코드 셀을 실제 커널로 실행했으며 실패한 assertion이나 error output이 없다.

## 4. 최적화

- [x] `VanillaGD`와 velocity 상태·`reset()`을 갖는 `Momentum(beta=0.9)`을 직접 구현했다. 구현: [`src/optimizer.py`](src/optimizer.py)
- [x] 목적 함수와 Gradient를 외부에서 받아 전체 위치·손실 history를 반환하는 실행 함수를 구현했다.
- [x] `f(x,y)=x^2+y^2`, 초기점 `(5,5)`, Vanilla GD `lr=0.1`, 100회 후 반경은 `1.4404e-9`로 0.1 기준을 통과했다.
- [x] 원형 함수에서 Vanilla GD와 Momentum 경로 및 손실을 비교했다. 결과: [`outputs/optimizer_sphere_comparison.png`](outputs/optimizer_sphere_comparison.png)
- [x] 학습률 경계를 실제 수학에 맞게 검증했다: `lr=0.5` 한 단계 수렴, `lr=1` 등진폭 진동, `lr=1.1` 발산. 결과: [`outputs/optimizer_learning_rate_behavior.png`](outputs/optimizer_learning_rate_behavior.png)
- [x] `f(x,y)=x^2+10y^2`, 동일 `lr=0.01`, 100회에서 Vanilla GD 손실 `0.439699`, Momentum 손실 `0.00247956`을 비교했다. 결과: [`outputs/optimizer_ellipse_comparison.png`](outputs/optimizer_ellipse_comparison.png)
- [x] 관련 단위 테스트를 작성하고 통과했다. 테스트: [`tests/test_optimizer.py`](tests/test_optimizer.py)

## 5. 확률·통계와 손실 함수

- [x] 정규분포 PDF와 Bernoulli PMF를 수식 그대로 NumPy로 구현했다. 구현: [`src/probability.py`](src/probability.py)
- [x] `N(0,1)`과 `N(2,0.5)` PDF를 비교했고, `0.5`를 표준편차로 명시했다.
- [x] `B(0.3)`과 `B(0.7)` PMF를 비교했다. 결과: [`outputs/probability_distributions.png`](outputs/probability_distributions.png)
- [x] max-shift를 사용한 안정적 Softmax를 구현했다. Extreme logits의 합 오차는 `1.110e-16`으로 `1e-6` 기준을 통과했다.
- [x] 독립 Gaussian 오차와 고정 분산에서 MSE 최소화가 MLE와 동치임을 likelihood, log-likelihood, NLL 순서로 유도했다.
- [x] Bernoulli likelihood에서 Binary Cross-Entropy 최소화가 MLE와 동치임을 유도했다.
- [x] Categorical likelihood와 one-hot target에서 Categorical Cross-Entropy 최소화가 MLE와 동치임을 유도했다.
- [x] 확률·손실 노트북의 전체 코드 셀을 실제 커널로 실행했으며 error output이 없다. 노트북: [`notebooks/probability_loss.ipynb`](notebooks/probability_loss.ipynb)
- [x] 관련 단위 테스트를 작성하고 통과했다. 테스트: [`tests/test_probability.py`](tests/test_probability.py)

## 6. 실행, 문서, 코드 품질

- [x] Python 3.8 이상 문법을 사용하고 허용 의존성 및 버전을 [`requirements.txt`](requirements.txt)에 명시했다.
- [x] 수학 구현은 NumPy, 시각화는 Matplotlib 기반이며 PyTorch, TensorFlow, JAX, SciPy, scikit-learn을 import하지 않았다.
- [x] 모든 `src/`, `scripts/` 함수·클래스에 Docstring을 작성했고 공개 API에 타입 힌트를 작성했다.
- [x] 핵심 수식을 코드 주석 또는 노트북 Markdown에 기록했다.
- [x] seed 42를 사용해 Power Iteration 초기 벡터와 합성 이미지를 재현 가능하게 만들었다.
- [x] 모든 필수 PNG를 `outputs/`에 저장했다.
- [x] 설치, 테스트, 실행, 구현, 실제 결과, 주의점을 루트 [`README.md`](README.md)에 기록하고 PNG를 상대 경로로 연결했다.
- [x] [`scripts/generate_outputs.py`](scripts/generate_outputs.py) 한 명령으로 필수 PNG 8개를 다시 생성하고 수치 허용 기준을 검증한다.
- [x] `python -m unittest discover -s tests -v`: 42개 테스트 통과, 실패 0개.
- [x] `python -m compileall src scripts tests`: 문법 오류 없음.
- [x] `python scripts/generate_outputs.py`: 필수 수치 검사와 8개 PNG·샘플 이미지 검사 통과.

## 7. 수동 제출 작업

- [ ] Git 저장소를 초기화하고 변경 파일을 commit한다. 현재 작업 디렉터리는 아직 Git 저장소가 아니다.
- [ ] GitHub에 원격 저장소를 생성하고 push한다.
- [ ] GitHub에서 README 이미지와 두 노트북의 렌더링을 최종 확인한다.
- [ ] 제출 시스템에 GitHub Repository URL을 입력한다.

권장 명령 예시는 다음과 같다. 원격 URL과 공개 여부는 사용자가 결정한다.

```bash
git init
git add .
git commit -m "Complete advanced AI math mission"
git branch -M main
git remote add origin <GITHUB_REPOSITORY_URL>
git push -u origin main
```

## 8. 선택 보너스 - 필수 평가와 분리

- [ ] Adam 옵티마이저 구현 및 Vanilla GD, Momentum과 비교
- [ ] Hessian 기반 Newton Method 구현 및 GD와 비교
- [ ] Entropy, KL-Divergence, Cross-Entropy 직접 구현

보너스 항목은 선택 사항이며 현재 필수 미션의 완료 상태에 영향을 주지 않는다. 필요할 경우 [`phase/08_bonus_optional.md`](phase/08_bonus_optional.md)를 별도로 진행한다.
