"""
src/paths.py — 프로젝트 경로 상수 모듈

[목적]
    code_v2/ 폴더 내부의 모든 파일이 프로젝트 루트(생산 및 운영관리 학회/)에 있는
    data/ 폴더와 logs/ 폴더를 안정적으로 찾게 해준다.

[핵심 아이디어]
    __file__ 은 현재 실행 중인 .py 파일의 절대 경로를 자동으로 가져온다.
    이를 기준으로 상위 폴더를 찾아 올라가면 어디서 실행해도 동일한 루트를 얻는다.

[왜 이런 중앙집중 모듈이 필요한가]
    경로 리터럴("data/raw/...") 이 코드 곳곳에 흩어지면 폴더 이동 시 수십 곳을 고쳐야 한다.
    본 모듈 하나만 고치면 전체 시스템이 새 경로를 따라가도록 만든다.
"""

from __future__ import annotations          # 타입힌트 전방 참조 허용

from pathlib import Path                     # 경로 조작의 표준 도구 — OS 무관


# ════════════════════════════════════════════════════════════════
# 프로젝트 루트 탐지
# ════════════════════════════════════════════════════════════════

# 현재 이 파일의 절대 경로 — 예: C:/...생산 및 운영관리 학회/code_v2/src/paths.py
_THIS_FILE = Path(__file__).resolve()

# 이 파일은 code_v2/src/ 에 있으므로, 2단계 상위가 code_v2/
CODE_V2_ROOT = _THIS_FILE.parent.parent

# 단일 루트 정책: 모든 데이터·문서·로그가 code_v2/ 안에 위치
# PROJECT_ROOT 변수명은 코드 호환성을 위해 유지하되 의미는 'code_v2 루트'와 동일
PROJECT_ROOT = CODE_V2_ROOT


# ════════════════════════════════════════════════════════════════
# 데이터 경로 (프로젝트 루트 기준)
# ════════════════════════════════════════════════════════════════

# KOSIS 원본 CSV 폴더 — kosis_C22_..., kosis_C25_... 등이 들어있음
KOSIS_DIR = PROJECT_ROOT / "data" / "raw" / "kosis"

# KAMP 사출성형기 원본 데이터 — labeled_data.csv 등
KAMP_MOLDING_DIR = PROJECT_ROOT / "data" / "raw" / "kamp" / "04_Dataset_Molding" / "dataset"

# 전처리 결과물이 저장되는 폴더 — kamp_capacity_params.json, industry_config.json 등
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Plan DAG 실행 로그가 쌓이는 폴더 — 감사 추적용
LOGS_PLANS_DIR = PROJECT_ROOT / "logs" / "plans"


# ════════════════════════════════════════════════════════════════
# 헬퍼 함수
# ════════════════════════════════════════════════════════════════

def kosis_csv(industry_code: str) -> Path:
    """특정 업종의 KOSIS CSV 절대 경로를 반환한다.

    Args:
        industry_code: "C22" 또는 "C25"

    Returns:
        Path — 예: .../data/raw/kosis/kosis_C22_2016-01_2026-02.csv
    """
    # 파일명 규칙이 고정되어 있으므로 포맷 문자열로 조립
    return KOSIS_DIR / f"kosis_{industry_code}_2016-01_2026-02.csv"


def ensure_dir(p: Path) -> Path:
    """폴더가 없으면 만들고 경로를 반환. 로그·processed 파일 생성 전 호출."""

    # parents=True: 중간 폴더도 자동 생성. exist_ok=True: 이미 있어도 에러 없음.
    p.mkdir(parents=True, exist_ok=True)
    return p
