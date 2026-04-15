"""
src/functions/f_capacity.py — 공장 생산 능력 상한 산출 (Layer 2)

[역할]
    KAMP 사출성형기 데이터에서 미리 추출된 4개 상수(JSON)를 읽어
    월 단위 양품 생산 능력 C_max 를 계산한다.

[중요한 설계 결정]
    본 함수는 KAMP 원시 로그(7,996행)를 매 호출마다 재처리하지 않는다.
    scripts/extract_kamp_capacity.py가 1회 실행되어 JSON 상수를 만들고,
    본 함수는 그 JSON만 읽는다. 이렇게 분리한 이유:
      1) 원본 7,996행 로딩은 매 호출마다 할 필요 없음 (값이 안 바뀜)
      2) JSON은 사람이 읽고 수정 가능 — 민감도 실험 시 수치 조작 용이
      3) Layer 2 함수의 "순수성"을 유지 (무거운 I/O를 분리)

[공식]
    theoretical = planned_hours × 3600 / cycle_time_sec
    effective   = theoretical × uptime_ratio × (1 - defect_rate)

[단위 주의]
    effective_units는 '개수'다. f_min_production에서 수요 지수와 비교 시
    index_to_unit_scale 로 단위를 맞춰야 한다. (DATA.md §1.2 참조)
"""

from __future__ import annotations

import json                                     # KAMP 파라미터 JSON 로드
from pathlib import Path                         # 절대 경로 조작

# 스키마 import — 입출력 타입 계약
from src.schemas import CapacityInput, CapacityOutput
from src.paths import PROJECT_ROOT               # 경로 기준점


def f_capacity(inp: CapacityInput) -> CapacityOutput:
    """월 양품 생산 능력 C_max 를 산출한다.

    [플로우]
        1) JSON 경로를 절대 경로로 정규화
        2) JSON 파싱 → 4개 파라미터 추출
        3) 선택적으로 uptime_ratio 오버라이드 (민감도 분석용)
        4) 공식 적용 → theoretical, effective 계산
        5) CapacityOutput 반환
    """

    # 1) 경로 정규화 — 입력이 상대경로("data/processed/...")여도 프로젝트 루트 기준으로 해석
    raw_path = Path(inp.kamp_params_path)

    # is_absolute(): 이미 절대 경로면 그대로, 상대면 프로젝트 루트와 결합
    params_path = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)

    # 파일 부재 시 명확한 오류 — 사용자가 먼저 extract_kamp_capacity.py를 실행해야 함
    if not params_path.exists():
        raise FileNotFoundError(
            f"KAMP 파라미터 JSON이 없습니다: {params_path}\n"
            f"먼저 `python code_v2/scripts/extract_kamp_capacity.py`를 실행하세요."
        )

    # 2) JSON 파싱 — with 블록으로 파일 자동 닫힘
    # encoding='utf-8': JSON은 표준적으로 UTF-8 (BOM 없음)
    with params_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    # JSON 스키마 가정: {"parameters": {cycle_time_sec, uptime_ratio, defect_rate, planned_hours_per_month}, ...}
    params = raw["parameters"]

    # 4개 상수 추출 — 각각의 의미와 단위 주석
    cycle_time_sec = float(params["cycle_time_sec"])             # 1개 생산에 걸리는 초 (중앙값)
    uptime_ratio = float(params["uptime_ratio"])                 # 0~1, 가동 비율
    defect_rate = float(params["defect_rate"])                   # 0~1, 불량 비율
    # JSON에도 planned_hours가 있지만, 본 연구는 CapacityInput의 값을 우선 사용
    # 이렇게 하면 민감도 분석에서 계획 가동시간을 다양하게 바꿀 수 있음
    planned_hours = inp.planned_hours_per_month

    # 3) 가동률 오버라이드 — CapacityInput에서 제공되면 JSON 값 대체
    # None이 기본값, 민감도 분석 시 {0.75, 0.85, 0.95} 등 주입
    if inp.uptime_ratio_override is not None:
        uptime_ratio = inp.uptime_ratio_override

    # 4) 공식 적용
    # theoretical: 순수 산술. 시간(초) ÷ 사이클타임(초) = 개수
    # 3600: 1시간 = 3600초 변환
    seconds_per_month = planned_hours * 3600.0
    theoretical = seconds_per_month / cycle_time_sec

    # effective: 가동 손실과 불량 손실을 순차 적용
    # 괄호 순서 중요 — (1-defect)가 불량 보정
    effective = theoretical * uptime_ratio * (1.0 - defect_rate)

    # int(...): 반올림이 아닌 버림. 보수적 추정 (0.5개는 만들 수 없음)
    # 이렇게 해야 f_min_production에서 "소수 개수 권고" 같은 이상한 결과 회피
    theoretical_int = int(theoretical)
    effective_int = int(effective)

    # 5) 출력 조립 — 감사 추적을 위해 입력 상수도 에코백
    return CapacityOutput(
        cycle_time_sec=cycle_time_sec,
        uptime_ratio=uptime_ratio,
        defect_rate=defect_rate,
        planned_hours_per_month=planned_hours,
        theoretical_units=theoretical_int,
        effective_units=effective_int,
        dataset_source=str(raw.get("dataset_name", "unknown")),
        extracted_at=str(raw.get("extracted_at", "unknown")),
    )
