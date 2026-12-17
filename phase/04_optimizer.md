# Phase 04 - 최적화와 수렴 경로

기존 Phase 결과를 먼저 확인하고 `src/optimizer.py`에 Vanilla GD와 Momentum을 직접 구현해 줘. 실제 비교 실험, 테스트, PNG 저장까지 완료한다.

## 대상 파일

- `src/optimizer.py`
- `tests/test_optimizer.py`
- `outputs/optimizer_sphere_comparison.png`
- `outputs/optimizer_learning_rate_behavior.png`
- `outputs/optimizer_ellipse_comparison.png`

## 구현 요구사항

### 옵티마이저

- `VanillaGD` 클래스와 `Momentum` 클래스를 구현한다.
- Momentum은 `beta=0.9`를 기본으로 하며 속도 상태를 명시적으로 보관하고 초기화할 수 있게 한다.
- update 수식, 매개변수 shape, 양의 학습률과 beta 범위를 검증한다.
- 목적 함수와 gradient를 외부에서 받아 반복하고 전체 위치/손실 history를 반환하는 재사용 가능한 최적화 실행 함수를 만든다.

### 실험 1: 원형 2차 함수

- `f(x,y)=x^2+y^2`, gradient `(2x,2y)`, 초기점 `(5,5)`를 사용한다.
- Vanilla GD `lr=0.1`, 100회 후 원점 반경 0.1 이내인지 assertion으로 확인한다.
- Vanilla GD와 Momentum의 경로를 동일한 등고선 Figure 위에 서로 다른 marker/점선으로 겹쳐 비교한다.

### 실험 2: 학습률 거동

미션 문구의 “lr=0.5 이상에서 발산”을 수학적으로 거짓되게 연출하지 않는다. 이 함수의 GD 갱신은 `x_{t+1}=(1-2lr)x_t`이므로 다음을 실제 결과와 함께 보여 준다.

- `lr=0.5`: 한 번에 0으로 수렴
- `lr=1.0`: 부호가 바뀌며 같은 크기로 진동
- `lr>1.0`의 대표값(예: `1.1`): 발산

학습률별 loss 또는 반경 변화를 한 Figure에 그리고 안정 조건 `0 < lr < 1`을 설명한다. 이로써 원 요구의 큰 학습률 발산 현상을 검증하면서 경계값의 정확한 동작도 기록한다.

### 실험 3: 타원형 2차 함수

- `f(x,y)=x^2+10y^2`, gradient `(2x,20y)`, 초기점 `(5,5)`를 사용한다.
- 안정적인 동일 학습률(예: `0.05`보다 작거나 같은 값을 실제 실험으로 선정)에서 Vanilla GD와 Momentum을 비교한다.
- 두 경로를 같은 등고선 위에 표시하고, iteration별 loss도 함께 보여 Momentum의 장단점을 실제 수치로 해석한다.
- 특정 설정에서 Momentum이 무조건 더 좋다고 하드코딩하지 말고, 결과에 근거해 설명한다.

## 코드 품질과 테스트

- NumPy로 직접 구현하며 SciPy, scikit-learn, 자동 미분 라이브러리를 사용하지 않는다.
- 모든 공개 클래스/함수에 타입 힌트와 Docstring, 핵심 수식 주석을 넣는다.
- `unittest`로 단일 update, Momentum 상태, sphere 수렴, 잘못된 하이퍼파라미터, lr 경계 거동을 검증한다.
- Figure는 headless 환경에서 저장되고 열린 Figure는 닫혀야 한다.

## 실행과 검증

- 세 PNG를 실제로 생성한다.
- 전체 unit test와 compileall을 실행한다.
- 마지막 답변에 각 실험의 최종 위치/손실, 학습률 경계 해석, 생성 파일을 요약한다.

