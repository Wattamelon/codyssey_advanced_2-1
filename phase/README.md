# AI 수학 미션 단계별 Codex 프롬프트

이 디렉터리의 문서는 VS Code의 Codex 채팅에 **파일 내용을 통째로 붙여 넣어** 사용하는 작업 지시서다. 아래 순서대로 진행한다. 각 단계는 이전 단계의 결과를 먼저 점검하고, 필요한 코드 수정과 실행 검증까지 끝내도록 작성되어 있다.

## 권장 진행 순서

1. `00_project_setup.md` - 프로젝트 구조와 공통 실행 기반 구성
2. `01_linear_algebra.md` - 행렬 변환, Power Iteration, SVD 이미지 압축
3. `02_calculus.md` - 중심차분 수치 미분과 Gradient 시각화
4. `03_backprop_notebook.md` - 2층 신경망 역전파 유도 노트북
5. `04_optimizer.md` - Vanilla GD, Momentum과 수렴 경로 비교
6. `05_probability_loss.md` - 확률 분포, Softmax, 손실 함수와 MLE 연결
7. `06_integration_readme.md` - 통합 실행 스크립트와 사용자 README 완성
8. `07_final_audit.md` - 전체 요구사항 감사, 재실행, 최종 정리
9. `08_bonus_optional.md` - 선택 보너스 과제

## 사용 원칙

- 반드시 번호 순서대로 실행한다.
- Codex가 작업을 마치면 변경 파일, 실행 명령, 테스트 결과, 남은 문제를 보고하게 한다.
- 단계가 실패하면 다음 단계로 넘어가기 전에 같은 채팅에서 오류를 해결한다.
- `08_bonus_optional.md`는 필수 결과물이 완성된 후에만 실행한다.
- 원본 미션 PDF는 참고 자료이며, 프로젝트 코드에서 수정하거나 삭제하지 않는다.

## 미션 전체의 공통 제약

- Python 3.8 이상을 지원한다.
- 수학 계산과 알고리즘 구현에는 NumPy만 사용한다.
- Matplotlib과 Seaborn은 시각화에만 사용한다.
- `np.linalg.eig`는 Power Iteration 검증에만 사용한다.
- SVD 실험의 `np.linalg.svd`는 허용하되, PCA나 최적화 라이브러리는 사용하지 않는다.
- PyTorch, TensorFlow, JAX, scikit-learn의 PCA/최적화 함수, 자동 미분은 사용하지 않는다.
- 모든 공개 함수와 클래스에 Docstring을 작성하고, 핵심 수식은 주석 또는 노트북 Markdown에 명시한다.
- 재현성을 위해 `np.random.seed(42)` 또는 동등한 지역 RNG 시드를 사용한다.
- 모든 시각화 결과는 `outputs/`에 PNG로 저장하며, headless 환경에서도 실행되게 한다.

