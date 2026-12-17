# Phase 06 - 통합 실행과 README 완성

지금까지 구현된 전체 저장소를 읽고, 사용자가 처음 clone한 뒤 결과를 재현할 수 있도록 통합 실행 흐름과 루트 `README.md`를 완성해 줘. 누락이나 오류를 발견하면 이 단계에서 함께 수정한다.

## 통합 실행 스크립트

- `scripts/generate_outputs.py`를 작성한다.
- 저장소 루트에서 `python scripts/generate_outputs.py`로 실행 가능해야 한다.
- 스크립트는 선형대수, 미적분, 최적화, 확률 분포의 모든 필수 PNG를 `outputs/`에 결정론적으로 다시 생성한다.
- 실행 시 각 실험의 핵심 수치와 통과 여부를 간결히 출력한다.
- 기존 출력 파일을 무분별하게 삭제하지 않으며, 예상 파일만 같은 이름으로 갱신한다.
- 실패를 숨기지 말고 assertion 또는 명확한 예외로 중단한다.

## README 필수 내용

루트 `README.md`를 한국어로 작성하고 다음을 포함한다.

1. 프로젝트 제목과 미션 개요
2. 학습 목표
3. 디렉터리 구조와 각 핵심 파일 설명
4. Python 3.8+ 가상환경 생성, 의존성 설치, 테스트, 전체 결과 생성, 노트북 실행 방법
5. 구현 내용
   - 행렬 변환과 determinant-면적비
   - Power Iteration과 `np.linalg.eig` 검증
   - SVD 이미지 압축과 k=100의 effective rank 처리
   - 중심차분과 gradient
   - 역전파 연쇄 법칙과 고정 예제 체크포인트
   - Vanilla GD/Momentum 및 학습률 안정성
   - 확률 분포, Softmax, MSE/CE와 MLE
6. 실제 실행으로 얻은 주요 수치 결과 요약
7. `outputs/`의 주요 PNG를 상대 경로로 삽입해 GitHub에서 보이게 구성
8. 수학적/요구사항 주의점
   - 64x64 이미지에서 k=100은 effective rank 64
   - `x^2+y^2` GD에서 lr=0.5는 발산이 아니라 한 단계 수렴, lr=1은 진동, lr>1은 발산
9. 금지 라이브러리를 사용하지 않았다는 구현 범위
10. 샘플 이미지가 합성 데이터라면 생성 방식과 출처를 명시

결과 숫자는 예시 문구를 복사하지 말고 현재 코드를 실제 실행해 얻은 값만 기록한다.

## 검증

다음 명령을 실제로 실행하고 오류를 수정한다.

```bash
python -m unittest discover -s tests -v
python -m compileall src scripts tests
python scripts/generate_outputs.py
```

- README에 적힌 모든 경로와 명령이 실제로 존재하고 동작하는지 확인한다.
- 필수 PNG가 모두 존재하며 비어 있지 않은지 확인한다.
- 노트북 두 개가 유효한 JSON인지 확인한다.
- 마지막 답변에 통합 실행 결과, 생성된 PNG 목록, 수정한 오류, 남은 제약을 요약한다.

