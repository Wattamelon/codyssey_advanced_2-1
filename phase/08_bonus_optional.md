# Phase 08 - 선택 보너스 과제

필수 미션과 Phase 07 감사가 모두 통과한 경우에만 진행해 줘. 먼저 현재 필수 테스트가 전부 통과하는지 확인하고, 보너스 때문에 기존 API나 결과가 깨지지 않게 구현한다.

## 보너스 구현

### 1. Adam

- `src/optimizer.py`에 Momentum과 RMSProp을 결합한 Adam을 NumPy로 직접 구현한다.
- `beta1`, `beta2`, `epsilon`, timestep과 bias correction을 정확히 처리한다.
- Vanilla GD, Momentum, Adam을 동일 조건에서 비교하고 수렴 속도와 최종 loss를 Figure로 저장한다.

### 2. Newton Method

- Hessian을 입력받는 재사용 가능한 Newton optimizer를 구현한다.
- `np.linalg.solve`로 Newton step을 구하고 명시적 역행렬 계산은 피한다.
- singular Hessian 처리 방침을 문서화한다.
- 2차 함수에서 GD와 iteration 수, 계산 비용, 장단점을 비교한다.

### 3. 정보 이론

- `src/information_theory.py`에 entropy, cross-entropy, KL divergence를 NumPy로 직접 구현한다.
- 확률 검증과 log(0) 안정성을 처리한다.
- `H(p,q) = H(p) + D_KL(p||q)` 관계를 수치로 검증한다.

## 산출물과 품질

- 보너스별 `unittest`를 추가한다.
- `outputs/bonus_optimizer_comparison.png`와 필요한 정보 이론 시각화를 생성한다.
- README와 `MISSION_CHECKLIST.md`에 “선택 보너스” 섹션으로만 추가한다.
- 필수 의존성 외 라이브러리는 추가하지 않는다.
- 모든 공개 API에 타입 힌트, Docstring, 수식 주석을 작성한다.

## 검증과 보고

- 전체 기존 테스트와 보너스 테스트를 모두 실행한다.
- 필수 출력 재생성도 다시 실행한다.
- 마지막 답변에 각 보너스의 수치 결과, 테스트 결과, 기존 기능 회귀 여부를 요약한다.
