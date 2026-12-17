# NumPy로 직접 풀어보는 AI 수학

딥러닝의 기반이 되는 선형대수, 미적분, 역전파, 최적화, 확률·통계를 NumPy로 직접 구현하고 Matplotlib으로 시각화한 프로젝트다. 자동 미분이나 고수준 머신러닝 API에 의존하지 않고 계산 과정과 수학적 의미를 코드, 수식, 실험 결과로 연결한다.

## 학습 목표

- 행렬 곱이 2차원 공간을 어떻게 변형하고 determinant가 면적 변화율과 어떻게 연결되는지 설명한다.
- Power Iteration으로 지배 고유값·고유벡터를 구하고 SVD로 이미지의 저랭크 근사를 만든다.
- 중심차분과 Gradient의 기하학적 의미를 이해한다.
- 연쇄 법칙으로 2층 신경망의 역전파를 유도하고 NumPy 및 유한차분으로 검증한다.
- Learning Rate와 Momentum이 경사하강법의 안정성과 수렴 경로에 미치는 영향을 비교한다.
- MSE와 Cross-Entropy가 각각 Gaussian, Bernoulli, Categorical MLE와 연결되는 이유를 설명한다.

## 프로젝트 구조

```text
.
├── assets/
│   └── sample_grayscale.png        # SVD 실험용 64x64 합성 이미지
├── notebooks/
│   ├── backprop_derivation.ipynb   # 2층 신경망 순전파·역전파 유도
│   └── probability_loss.ipynb      # 분포, Softmax, 손실 함수와 MLE
├── outputs/                         # 실행으로 생성된 PNG 결과
├── scripts/
│   └── generate_outputs.py         # 전체 필수 PNG 통합 생성
├── src/
│   ├── backprop.py                 # 순전파, 역전파, gradient check
│   ├── calculus.py                 # 중심차분, 수치 Gradient
│   ├── linear_algebra.py           # 행렬 변환, Power Iteration, SVD
│   ├── optimizer.py                # Vanilla GD, Momentum
│   ├── plotting.py                 # headless PNG 저장 공통 기능
│   └── probability.py              # PDF, PMF, 안정적 Softmax
├── tests/                           # 표준 라이브러리 unittest 테스트
└── requirements.txt
```

## 실행 환경과 설치

Python 3.8 이상이 필요하다. 저장소 루트에서 다음 명령을 실행한다.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

전체 테스트와 문법 검사는 다음과 같다.

```bash
python -m unittest discover -s tests -v
python -m compileall src scripts tests
```

모든 필수 PNG를 결정론적으로 다시 생성하려면 다음 한 명령을 사용한다.

```bash
python scripts/generate_outputs.py
```

스크립트는 seed를 42로 고정하고 기존 결과를 무분별하게 삭제하지 않는다. 예상된 파일만 같은 이름으로 갱신하며, 허용 오차나 산출물 검사가 실패하면 즉시 오류를 발생시킨다.

노트북은 VS Code에서 저장소 루트를 연 뒤 Python 커널을 선택해 위에서 아래로 실행할 수 있다. Jupyter가 별도로 설치된 환경에서는 다음 명령도 사용할 수 있다. Jupyter 자체는 미션 런타임 의존성이 아니므로 `requirements.txt`에는 포함하지 않았다.

```bash
jupyter notebook notebooks/backprop_derivation.ipynb
jupyter notebook notebooks/probability_loss.ipynb
```

## 구현 및 실제 실행 결과

### 1. 선형대수

회전 45도, 스케일링 `S(2, 0.5)`, 수평 전단 `Sh(1)`을 단위 원에 적용했다. Shoelace 공식으로 측정한 면적비와 `abs(det(A))`의 상대 오차는 세 변환 모두 실행 결과 `0.000%`였다.

Power Iteration은 Rayleigh quotient와 부호 불변 수렴 판정을 사용한다. `A=[[4,1],[1,3]]`에서 23회 만에 최대 고유값 `4.61803399`로 수렴했으며, 검증 전용 `np.linalg.eig` 결과와의 상대 오차는 표시 정밀도에서 `0.000%`였다. `np.linalg.eig`는 Power Iteration 내부에서 사용하지 않는다.

SVD 실험의 복원 MSE는 `k=10`에서 `2.93e-4`, `k=50`에서 `2.51e-6`, 요청 `k=100`에서 약 `2.60e-31`이었다.

![행렬 변환](outputs/linear_transformations.png)

![Power Iteration](outputs/power_iteration.png)

![SVD 이미지 복원](outputs/svd_compression.png)

### 2. 미적분

중심차분

```text
f'(x) ≈ (f(x+h) - f(x-h)) / (2h)
```

으로 `f(x)=x²`, `x=3`을 계산한 결과 `6.0000000000`, 해석적 값 6과의 절대 오차는 `3.931e-11`이었다. `f(x,y)=x²+y²`의 Gradient `(2x,2y)`는 등고선 접선 `(-2y,2x)`과 내적이 0이므로 등고선에 수직이다.

![Gradient와 등고선](outputs/calculus_gradient.png)

### 3. 2층 신경망 역전파

고정 예제는 `x=[1,0]`, `W1=[[0.1,0.2],[0.3,0.4]]`, `W2=[0.5,0.6]`, Sigmoid, BCE, `y_true=1`을 사용한다.

| 체크포인트 | 실행 결과 |
|---|---:|
| `z1` | `[0.1000, 0.3000]` |
| `a1` | `[0.5250, 0.5744]` |
| `z2` | `0.6072` |
| `y_pred` | `0.6473` |
| `dL/dz2` | `-0.3527` |
| `dL/dz1` | `[-0.0440, -0.0517]` |

손계산 체크포인트와 NumPy 계산은 소수점 4자리까지 일치했다. 유한차분 gradient check의 최대 절대 오차는 `W1=1.036e-10`, `W2=8.629e-11`이었다. 전체 수식과 shape는 [`notebooks/backprop_derivation.ipynb`](notebooks/backprop_derivation.ipynb)에 정리했다.

### 4. 최적화

`f(x,y)=x²+y²`, 초기점 `(5,5)`, 100회에서 Vanilla GD(`lr=0.1`)의 최종 반경은 `1.4404e-9`, 손실은 `2.07476e-18`이었다. Momentum(`lr=0.1`, `beta=0.9`)은 최종 반경 `0.0201625`, 손실 `0.000406527`이었다. 잘 조건화된 원형 함수에서는 이 설정의 Vanilla GD가 더 빠르므로 Momentum이 항상 우수하다고 해석하지 않는다.

![원형 함수 최적화](outputs/optimizer_sphere_comparison.png)

학습률별 갱신은 `x[t+1]=(1-2lr)x[t]`이다. 따라서 `lr=0.5`는 한 단계 만에 원점으로 수렴하고, `lr=1.0`은 같은 진폭으로 진동하며, `lr=1.1`은 발산한다. 15회 후 `lr=1.1`의 반경은 `108.944`, 손실은 `11868.8`이었다.

![학습률 경계](outputs/optimizer_learning_rate_behavior.png)

타원형 함수 `f(x,y)=x²+10y²`에서 동일한 `lr=0.01`로 100회 실행했을 때 Vanilla GD의 최종 손실은 `0.439699`, Momentum은 `0.00247956`이었다. Momentum은 y방향 진동을 만들지만 얕은 x방향을 가속했다.

![타원형 함수 최적화](outputs/optimizer_ellipse_comparison.png)

### 5. 확률·통계와 손실 함수

정규분포 `N(0,1)`과 `N(2,0.5)`를 비교했다. 여기서 두 번째 분포의 `0.5`는 **표준편차**다. Bernoulli `B(0.3)`, `B(0.7)`의 두 PMF도 같은 Figure에 표시했다.

Extreme logits `[1000,1001,999]`의 안정적 Softmax는 `[0.24472847, 0.66524096, 0.09003057]`이며 합과 1의 오차는 `1.110e-16`이었다.

![확률 분포](outputs/probability_distributions.png)

[`notebooks/probability_loss.ipynb`](notebooks/probability_loss.ipynb)에는 다음 관계를 likelihood부터 NLL까지 유도했다.

- 고정 분산의 독립 Gaussian 오차: MSE 최소화 = MLE
- Bernoulli 관측 모델: Binary Cross-Entropy 최소화 = MLE
- Categorical 관측 모델과 Softmax: Categorical Cross-Entropy 최소화 = MLE

## 수학적·요구사항 주의점

### 64x64 이미지와 k=100

64x64 행렬의 rank 상한은 64이므로 실제 rank-100 SVD는 존재하지 않는다. 코드는 `effective_k = min(requested_k, min(image.shape))`를 사용한다. 따라서 요청 `k=100`은 `effective k=64`인 full-rank 복원이며 Figure에도 두 값을 함께 표시한다.

### 경사하강법의 lr=0.5

`f(x,y)=x²+y²`의 Vanilla GD에서 안정 조건은 `0 < lr < 1`이다. 원 미션의 “lr=0.5 이상에서 발산”이라는 표현과 달리 정확히 `lr=0.5`에서는 한 단계 수렴하고 `lr=1`에서는 진동하며 `lr>1`에서 발산한다. 구현과 Figure는 실제 수학적 동작을 그대로 기록한다.

### 역전파 예시의 반올림 차이

주어진 값으로 연쇄 법칙을 계산하면 `dL/dz1`의 두 번째 원소는 `-0.0517`이다. 참고 예시의 `-0.0513` 대신 NumPy와 유한차분 검증이 모두 일치하는 값을 사용했다.

## 라이브러리 및 재현성

- 수학 계산과 알고리즘 구현: NumPy
- 시각화: Matplotlib, Seaborn
- Power Iteration 검증에서만 `np.linalg.eig` 사용
- seed: 42
- 모든 공개 함수와 클래스에 Docstring 및 타입 힌트 작성

PyTorch, TensorFlow, JAX 같은 자동 미분 라이브러리와 scikit-learn의 PCA·최적화 함수는 사용하지 않았다. SVD는 NumPy의 `np.linalg.svd`로 수행했다.

SVD 샘플 이미지는 외부 이미지를 가져온 것이 아니다. `src/linear_algebra.py`가 Gaussian blob, 동심원, checker pattern, 대각선 패턴과 seed 42의 작은 noise를 합성해 `assets/sample_grayscale.png`로 생성한다.
