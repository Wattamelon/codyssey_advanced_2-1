# Phase 01 - 선형대수 모듈

현재 저장소의 Phase 00 결과를 먼저 확인한 뒤 선형대수 필수 기능을 완성해 줘. 실제 코드, 테스트, PNG 산출물까지 만들어야 한다.

## 대상 파일

- `src/linear_algebra.py`
- `tests/test_linear_algebra.py`
- 필요하면 `assets/sample_grayscale.png`
- `outputs/linear_transformations.png`
- `outputs/power_iteration.png` 또는 결과를 명확히 보여 주는 동등한 PNG
- `outputs/svd_compression.png`

## 구현 요구사항

### 1. 행렬 변환

- `theta = np.linspace(0, 2*np.pi, 100)`으로 단위 원 점을 만든다.
- 회전 행렬 `R(theta)`, 스케일링 `S(2, 0.5)`, 전단 `Sh(k)` 생성 함수를 구현한다.
- 각 변환의 전/후 도형을 비교하는 시각화 함수를 작성한다. 세 변환을 읽기 좋은 하나의 Figure에 subplot으로 배치해도 된다.
- Shoelace 공식 등 NumPy 기반 방법으로 변환 전후 다각형 면적을 계산한다.
- 관측 면적비와 `abs(det(A))`의 상대 오차가 1% 이내인지 검증한다.
- 그림의 축 비율은 동일하게 하고 제목, 범례, 축 라벨, determinant와 면적 오차를 표시한다.

### 2. Power Iteration

- 행렬, 초기 벡터, tolerance, 최대 반복 횟수를 입력받아 지배 고유값과 정규화된 고유벡터, 반복 횟수를 반환하는 Power Iteration을 직접 구현한다.
- 수렴 판정에서 고유벡터 부호가 반대인 경우를 같은 벡터로 취급한다.
- 고유값은 Rayleigh quotient로 계산한다.
- 미션 고정 행렬 `A = [[4, 1], [1, 3]]`에 적용한다.
- `np.linalg.eig`는 이 결과를 검증하는 코드에서만 호출한다. 알고리즘 내부에서는 절대 호출하지 않는다.
- 최대 고유값 상대 오차가 5% 이내인지 검증하고, 실제 값과 오차를 출력 또는 Figure에 기록한다.

### 3. SVD 이미지 압축/복원

- 2차원 grayscale 배열을 입력받아 SVD로 rank-k 복원하는 함수와 압축률 또는 저장 파라미터 수를 계산하는 함수를 구현한다.
- `np.linalg.svd`는 사용할 수 있다.
- 입력값 차원, `k > 0` 등을 검증하고 복원 픽셀을 유효 범위로 clip한다.
- 64x64 이하 grayscale 샘플 이미지를 사용한다. 저장소에 적절한 이미지가 없으면 NumPy로 재현 가능한 패턴 이미지를 생성해 `assets/sample_grayscale.png`로 저장하되, README에서 합성 데모 이미지임을 밝힐 수 있게 코드 출처를 명확히 한다.
- 원본과 `k=10, 50, 100` 복원을 하나의 Figure에 비교한다.
- 64x64 이미지에서는 `k=100`이 불가능하므로 `effective_k = min(k, min(image.shape))`로 처리한다. 제목에 요청 k와 실제 k를 모두 표시하고, k=100이 full-rank 복원임을 오해 없이 드러낸다.

## 코드 품질과 테스트

- 모든 공개 함수에 타입 힌트, Docstring, 입력 검증을 넣는다.
- 핵심 행렬 수식과 SVD 복원식 `A_k = U_k @ diag(S_k) @ Vt_k`를 주석에 쓴다.
- `unittest`로 회전/스케일/전단의 determinant-면적비, Power Iteration 오차, SVD 출력 shape와 k 경계 처리를 테스트한다.
- 테스트에서 GUI 창을 열지 않는다.

## 실행과 검증

- 모듈을 직접 실행하거나 명확한 demo 함수를 호출하면 세 PNG가 `outputs/`에 생성되게 한다.
- `python -m unittest discover -s tests -v`를 실행한다.
- 생성된 PNG가 비어 있지 않은지 확인한다.
- 마지막 답변에 수치 검증 결과와 생성 파일을 요약한다.

