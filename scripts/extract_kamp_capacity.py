"""
scripts/extract_kamp_capacity.py — KAMP 사출성형기 센서 로그에서 4개 상수 추출 (1회 실행)

[역할]
    7,996 사이클의 원시 labeled_data.csv에서 다음 4개 상수를 뽑아
    data/processed/kamp_capacity_params.json 에 저장한다.

    1) cycle_time_sec   — Cycle_Time 컬럼의 중앙값
    2) defect_rate      — PassOrFail == "N" 비율
    3) uptime_ratio     — 실측 불가 → 업계 표준 0.85 (본 연구 가정, 민감도 대상)
    4) planned_hours_per_month — 정책값 160시간 (8h × 20일)

[왜 중앙값인가]
    평균은 이상치(센서 오류로 인한 극단값)에 민감.
    사이클타임은 기계 특성상 하한은 존재해도 상한은 드물게 크게 튐 → 중앙값이 robust.

[실행 방법]
    프로젝트 루트에서:
        python code_v2/scripts/extract_kamp_capacity.py

    결과 확인:
        cat data/processed/kamp_capacity_params.json
"""

from __future__ import annotations

import json                                         # 출력 JSON 직렬화
import sys                                          # sys.path 조정 (스크립트에서 src import하기 위해)
from datetime import datetime, timezone              # 추출 시각 ISO 포맷
from pathlib import Path                              # 경로 조작

# 이 스크립트는 code_v2/scripts/에 있고, src/paths.py를 import하려면 code_v2를 sys.path에 추가
_THIS = Path(__file__).resolve()
# scripts/ 의 상위가 code_v2/, 거기서 시작점 필요
sys.path.insert(0, str(_THIS.parent.parent))

import pandas as pd                                  # 7996행 CSV 로드·통계 계산

from src.paths import KAMP_MOLDING_DIR, PROCESSED_DIR, ensure_dir


# ════════════════════════════════════════════════════════════════
# 추출 파라미터 (본 연구 가정값)
# ════════════════════════════════════════════════════════════════

# 업계 표준 가동률 — KAMP 18일 연속 관측만으로 실측 어려워 가정
# 민감도 분석 시 {0.75, 0.85, 0.95}로 바꿔 재실행 (EVALUATION.md §4.2 참조)
ASSUMED_UPTIME_RATIO = 0.85

# 월 계획 가동시간 — 단일 교대, 월 20 가동일 가정
# 24시간 연속 가동(3교대)이면 480~720 시간으로 확대
ASSUMED_PLANNED_HOURS_PER_MONTH = 160.0


# ════════════════════════════════════════════════════════════════
# 메인
# ════════════════════════════════════════════════════════════════

def main() -> None:
    """실행 진입점."""

    # 원본 데이터 경로 — labeled_data.csv가 f_capacity 산출의 유일한 근거
    src_csv = KAMP_MOLDING_DIR / "labeled_data.csv"

    # 부재 시 사용자에게 명확한 안내 — KAMP 다운로드 가이드
    if not src_csv.exists():
        raise FileNotFoundError(
            f"KAMP 사출성형기 원본 CSV 없음: {src_csv}\n"
            f"kamp-ai.kr에서 SEQ=4 (사출성형기) 데이터셋을 다운받아 압축 해제하세요."
        )

    # CSV 로드 — 7996행이므로 메모리 부담 없음
    print(f"▶ 로딩: {src_csv}")
    df = pd.read_csv(src_csv)

    # ── 1) Cycle_Time 중앙값 ──
    # 0 이하 값은 센서 에러/대기 시간으로 간주하고 제외
    cycle_values = df.loc[df["Cycle_Time"] > 0, "Cycle_Time"].astype(float)
    cycle_time_median = float(cycle_values.median())
    print(f"  cycle_time_sec (median)  = {cycle_time_median:.4f}")

    # ── 2) Defect rate ──
    # PassOrFail 컬럼: "Y"=합격, "N"=불량. 결측/기타는 분모에도 포함시키지 않도록 필터
    labels = df["PassOrFail"].astype(str)
    n_total = int((labels.isin(["Y", "N"])).sum())
    n_fail = int((labels == "N").sum())
    defect_rate = (n_fail / n_total) if n_total > 0 else 0.0
    print(f"  defect_rate              = {defect_rate:.6f}  ({n_fail}/{n_total})")

    # ── 3/4) 가동률, 계획가동시간은 상수 ──
    print(f"  uptime_ratio (assumed)   = {ASSUMED_UPTIME_RATIO}")
    print(f"  planned_hours (assumed)  = {ASSUMED_PLANNED_HOURS_PER_MONTH}")

    # 관측 기간 — 로그에 기록하면 향후 재수집 시 동일 범위 확인 가능
    t_min = str(df["TimeStamp"].min())
    t_max = str(df["TimeStamp"].max())

    # 최종 JSON 객체 조립 — f_capacity가 이 구조를 그대로 파싱
    params_obj = {
        "dataset_name": "KAMP 사출성형기 (SEQ=4, 04_Dataset_Molding)",
        "source_file": str(src_csv),
        "extracted_at": datetime.now(timezone.utc).astimezone().isoformat(),  # 로컬 TZ 포함
        "source_period": f"{t_min} ~ {t_max}",
        "n_cycles_observed": int(len(df)),
        "parameters": {
            "cycle_time_sec": round(cycle_time_median, 4),
            "uptime_ratio": ASSUMED_UPTIME_RATIO,
            "defect_rate": round(defect_rate, 6),
            "planned_hours_per_month": ASSUMED_PLANNED_HOURS_PER_MONTH,
        },
        "assumptions": [
            f"uptime_ratio {ASSUMED_UPTIME_RATIO}은 18일 연속 관측만으로 실측이 어려워 업계 표준 가정",
            f"planned_hours_per_month {ASSUMED_PLANNED_HOURS_PER_MONTH}은 8시간 × 20일 단일 교대 가정",
            "민감도 분석에서 uptime ∈ {0.75, 0.85, 0.95}, planned_hours ∈ {120, 160, 200} 로 변동",
        ],
        "notes": "제품: CN7 W/S SIDE MLD'G RH (자동차 플라스틱 부품). C22 매칭.",
    }

    # 출력 경로 보장 후 JSON 저장
    out_dir = ensure_dir(PROCESSED_DIR)
    out_path = out_dir / "kamp_capacity_params.json"

    # ensure_ascii=False — 한글 주석 그대로, indent=2 가독성
    out_path.write_text(
        json.dumps(params_obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 결과 요약 출력 — ASCII만 사용 (Windows cp949 콘솔 호환)
    print(f"\n[OK] 저장 완료: {out_path}")

    # 바로 활용 가능한 이론/유효 생산량도 미리 계산해서 보여줌 — 사용자 검증 편의
    theoretical = ASSUMED_PLANNED_HOURS_PER_MONTH * 3600.0 / cycle_time_median
    effective = theoretical * ASSUMED_UPTIME_RATIO * (1.0 - defect_rate)
    print(f"  예상 이론 생산량: {int(theoretical):,}개/월")
    print(f"  예상 유효 생산량: {int(effective):,}개/월  (← f_capacity의 C_max)")


# CLI 시 진입점 — main()을 직접 실행
if __name__ == "__main__":
    main()
