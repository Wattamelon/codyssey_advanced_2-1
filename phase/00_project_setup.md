# Phase 00 - 프로젝트 기반 구성

현재 저장소에서 AI 수학 심화 미션을 구현할 기반을 만들어 줘. 설명만 하지 말고 실제 파일을 생성·수정하고 검증까지 수행해 줘.

## 먼저 할 일

1. 현재 디렉터리와 기존 파일을 확인한다.
2. 기존 사용자 파일은 덮어쓰거나 삭제하지 않는다.
3. 원본 PDF는 읽기 전용 참고자료로 유지한다.

## 구현 범위

다음 구조를 만든다. 빈 디렉터리는 `.gitkeep`으로 추적 가능하게 한다.

```text
src/
    __init__.py
notebooks/
outputs/
assets/
scripts/
tests/
```

다음 파일도 만든다.

- `requirements.txt`: `numpy>=1.21`, `matplotlib>=3.4`, `seaborn>=0.11`만 런타임 의존성으로 명시한다.
- `.gitignore`: Python 캐시, 가상환경, Jupyter 체크포인트, OS 임시 파일을 제외한다. 단, 미션 산출물인 `outputs/*.png`는 무시하지 않는다.
- `src/plotting.py`: headless 환경에서 안전하게 그림을 PNG로 저장하는 공통 보조 함수와 `outputs/` 생성 함수를 둔다. 공개 함수에는 Docstring과 타입 힌트를 쓴다.
- `tests/__init__.py`를 만든다.

## 공통 규칙

- Python 3.8 이상 문법만 사용한다. `X | Y` 같은 Python 3.10 전용 타입 문법은 쓰지 않는다.
- 계산은 NumPy, 시각화는 Matplotlib/Seaborn만 사용한다.
- 전역 시드는 42로 고정하되 가능한 경우 `np.random.default_rng(42)`를 지역적으로 사용한다.
- 소스 모듈 import만으로 Figure가 뜨거나 파일이 생성되는 부작용이 없어야 한다.
- 테스트 프레임워크는 표준 라이브러리 `unittest`를 사용한다. 추가 패키지를 요구하지 않는다.

## 검증

- `python -m unittest discover -s tests -v`가 현재 단계에서 오류 없이 실행되는지 확인한다.
- `python -m compileall src scripts tests`로 문법 오류를 검사한다.
- 마지막 답변에 생성·수정한 파일, 실행한 검증, 다음 단계 전에 해결할 문제가 있는지 요약한다.

