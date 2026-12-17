# Phase 02 - 미적분과 Gradient 시각화

현재 구현과 테스트를 먼저 읽고 기존 기능을 깨뜨리지 않는 방식으로 미적분 모듈을 완성해 줘. 코드뿐 아니라 테스트와 실제 PNG 산출물도 생성한다.

## 대상 파일

- `src/calculus.py`
- `tests/test_calculus.py`
- `outputs/calculus_gradient.png`

## 구현 요구사항

1. 중심차분법 기반 수치 미분 함수를 작성한다.
   - 공식은 `f'(x) ≈ (f(x+h) - f(x-h)) / (2h)`이다.
   - 기본 `h`는 안정적인 작은 양수로 두고, `h <= 0`은 명확한 예외로 처리한다.
   - `f(x)=x^2`, `x=3`에서 결과를 해석적 미분값 6과 비교하여 절대 오차가 `1e-4` 이내인지 확인한다.
2. 선택적으로 2변수 스칼라 함수의 수치 gradient도 재사용 가능한 함수로 구현한다.
3. `f(x,y)=x^2+y^2`의 등고선을 그리는 함수를 작성한다.
   - 여러 점에서 해석적 gradient `(2x, 2y)`를 화살표로 표시한다.
   - 화살표는 읽기 좋게 정규화하되 원점의 0 벡터를 안전하게 처리한다.
   - gradient가 등고선 접선에 수직이라는 의미를 Figure 캡션 또는 annotation으로 설명한다.
   - 동일 축척, 제목, 축 라벨, colorbar를 포함하고 `outputs/calculus_gradient.png`에 저장한다.

## 코드 품질과 테스트

- 모든 공개 함수에 타입 힌트와 Docstring을 작성하고 중심차분 수식을 주석에 명시한다.
- `unittest`로 `x^2`, `sin(x)`의 수치 미분 정확도, 잘못된 `h`, 2변수 gradient 정확도를 확인한다.
- 시각화 함수가 지정 경로에 비어 있지 않은 PNG를 만드는지 확인하되 테스트 종료 후 임시 파일은 안전하게 정리한다.
- import 시 실행 부작용이 없어야 한다.

## 실행과 검증

- 데모를 실행해 실제 PNG를 생성한다.
- `python -m unittest discover -s tests -v`와 `python -m compileall src tests`를 실행한다.
- 마지막 답변에 `x=3`에서의 수치 미분값, 오차, 생성 파일과 테스트 결과를 적는다.

