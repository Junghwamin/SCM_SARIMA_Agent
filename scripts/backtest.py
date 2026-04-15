"""
scripts/backtest.py — Walk-forward 백테스팅 (code_v3_sarima)

[역할]
    METHODOLOGY.md §6 에 정의된 walk-forward 평가를 수행한다.
    Test 구간(기본 2025-01 ~ 2026-02, 14개월) 의 각 시점 t 에서:

      1) Train = (t - lookback_months) ~ (t - 1)
      2) f_demand 로 시점 t 예측 → μ_t, σ_t
      3) f_capacity 로 C_max (상수)
      4) f_min_production → 권고치 R_t
      5) 실제 Y_t 와 비교하여 MAPE, Coverage, DFR, OOR 축적

    결과는 `logs/backtests/{experiment_tag}/` 디렉토리에 JSON + CSV 로 저장.

[code_v2 대비 핵심 변경]
    1. `--experiment-tag` 필수 — 결과를 폴더로 분리 저장 (baseline 보존 + 비교 가능)
    2. `--intervention / --no-intervention` — handle_outliers 토글
    3. `--lookback` 기본값은 **36 (baseline 재현성 보존)** — 신규 실험은 명시적으로 120 지정
    4. `--model` enum 에 "sarima" 추가
    5. 결과 JSON 에 git_commit + args + timestamp 메타데이터 기록 (재현성)

[실행 예시]
    # baseline 재현 (code_v2 동등)
    python scripts/backtest.py --lookback 36 --model arima --industry C22 \\
                               --experiment-tag baseline_lookback36

    # 신규 SARIMA + intervention
    python scripts/backtest.py --lookback 120 --model sarima --intervention \\
                               --industry C22 \\
                               --experiment-tag sarima_lookback120_intervention
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# src 모듈 import 위한 path 삽입
_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))

import pandas as pd

from src.schemas import DemandInput, CapacityInput, MinProductionInput
from src.functions import f_demand, f_capacity, f_min_production
from src.paths import kosis_csv, ensure_dir, PROJECT_ROOT


TEST_START = "2025-01"
TEST_END = "2026-02"


def _load_actual(industry_code: str) -> pd.Series:
    """실제 관측된 출하지수 시계열 로드."""
    df = pd.read_csv(kosis_csv(industry_code), encoding="utf-8-sig")
    df["연월"] = pd.to_datetime(df["연월"], format="%Y-%m")
    return df.set_index("연월")["출하지수"].astype(float)


def _git_commit() -> str:
    """현재 git HEAD 해시 — 재현성 메타. git 없으면 'unknown'."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward 백테스팅 (code_v3_sarima)")
    parser.add_argument("--industry", choices=["C22", "C25"], default="C22")
    parser.add_argument(
        "--model",
        choices=["moving_avg", "arima", "sarima", "prophet"],
        default="sarima",
        help="예측 모델 (기본 sarima — 본 프로젝트 기본 방법)",
    )
    parser.add_argument("--alpha", type=float, default=0.95, help="신뢰수준")
    parser.add_argument(
        "--lookback", type=int, default=36,
        help="학습 윈도우(개월). 기본 36 은 code_v2 baseline 재현용. "
             "신규 SARIMA 실험에서는 120 권장.",
    )
    parser.add_argument(
        "--intervention", dest="intervention", action="store_true",
        help="handle_outliers='intervention' 활성 (COVID 더미 주입, sarima/prophet 에서만 유효)",
    )
    parser.add_argument(
        "--no-intervention", dest="intervention", action="store_false",
        help="handle_outliers='none'",
    )
    parser.set_defaults(intervention=False)
    parser.add_argument(
        "--intervention-start", default="2020-03",
        help="개입 창 시작 YYYY-MM (METHODOLOGY.md §5.3 기본 2020-03)",
    )
    parser.add_argument(
        "--intervention-end", default="2021-06",
        help="개입 창 종료 YYYY-MM (기본 2021-06)",
    )
    parser.add_argument(
        "--experiment-tag", required=True,
        help="결과 저장 폴더 이름 — 실험 분리 보존용 (예: baseline_lookback36)",
    )
    args = parser.parse_args()

    print(f"▶ 백테스팅 시작 — tag={args.experiment_tag}")
    print(f"  업종={args.industry}  모델={args.model}  lookback={args.lookback}")
    print(f"  α={args.alpha}  intervention={args.intervention}")
    if args.intervention:
        print(f"  개입창 = {args.intervention_start} ~ {args.intervention_end}")

    actual = _load_actual(args.industry)

    # f_capacity 는 시점 무관 상수 — 1회만 계산
    capacity_result = f_capacity(CapacityInput())
    print(f"  C_max = {capacity_result.effective_units:,}개/월")

    test_months = pd.date_range(TEST_START, TEST_END, freq="MS")
    records: list[dict] = []

    handle_outliers = "intervention" if args.intervention else "none"

    for target_ts in test_months:
        target_str = target_ts.strftime("%Y-%m")

        demand_in = DemandInput(
            industry_code=args.industry,
            target_period=target_str,
            lookback_months=args.lookback,
            confidence_level=args.alpha,
            model=args.model,
            handle_outliers=handle_outliers,
            intervention_start=args.intervention_start,
            intervention_end=args.intervention_end,
        )

        try:
            demand_out = f_demand(demand_in)
        except Exception as e:
            print(f"  ✗ {target_str} 예측 실패: {e}")
            continue

        min_in = MinProductionInput(
            demand=demand_out,
            capacity=capacity_result,
            alpha=args.alpha,
            index_to_unit_scale=1.0,
        )
        min_out = f_min_production(min_in)

        if target_ts not in actual.index:
            continue
        y_actual = float(actual.loc[target_ts])

        error = demand_out.mean - y_actual
        abs_pct_err = abs(error) / y_actual * 100
        is_covered = demand_out.ci_lower <= y_actual <= demand_out.ci_upper
        is_fulfilled = min_out.recommended_min >= y_actual
        over_rec = max(0.0, min_out.recommended_min - y_actual) / y_actual * 100

        records.append({
            "target_period": target_str,
            "actual_Y": y_actual,
            "pred_mean_mu": demand_out.mean,
            "pred_std_sigma": demand_out.std,
            "ci_lower": demand_out.ci_lower,
            "ci_upper": demand_out.ci_upper,
            "recommended_min": min_out.recommended_min,
            "binding_constraint": min_out.binding_constraint,
            "abs_error": abs(error),
            "abs_pct_error": abs_pct_err,
            "in_ci": is_covered,
            "demand_fulfilled": is_fulfilled,
            "over_recommendation_pct": over_rec,
            "intervention_applied": demand_out.intervention_applied,
            "intervention_beta": demand_out.intervention_beta,
        })

        print(
            f"  {target_str}: μ={demand_out.mean:.1f}, Y={y_actual:.1f}, "
            f"|err|={abs(error):.1f} ({abs_pct_err:.1f}%), "
            f"CI_hit={is_covered}, fulfilled={is_fulfilled}"
            + (f", β={demand_out.intervention_beta:.2f}"
               if demand_out.intervention_beta is not None else "")
        )

    if not records:
        print("✗ 백테스팅 결과 없음 — 데이터·모델 확인 필요")
        sys.exit(1)

    result_df = pd.DataFrame(records)

    # ── 핵심 KPI ──
    mape = float(result_df["abs_pct_error"].mean())
    coverage = float(result_df["in_ci"].mean())
    dfr = float(result_df["demand_fulfilled"].mean())
    oor = float(result_df["over_recommendation_pct"].mean())

    print()
    print("=" * 60)
    print(f"최종 요약 지표 — tag={args.experiment_tag}")
    print("=" * 60)
    print(f"  MAPE            = {mape:.2f}%")
    print(f"  Coverage_{int(args.alpha*100)} = {coverage*100:.1f}%")
    print(f"  DFR             = {dfr*100:.1f}%")
    print(f"  OOR (평균)      = {oor:.2f}%")
    print(f"  N (평가 표본)   = {len(result_df)}")

    # ── 결과 저장 — 실험 태그별 폴더로 분리 ──
    tag_dir = ensure_dir(PROJECT_ROOT / "logs" / "backtests" / args.experiment_tag)

    # CSV — 시점별 원시 수치
    csv_path = tag_dir / f"{args.industry}_{args.model}_alpha{int(args.alpha*100)}.csv"
    result_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # JSON — KPI + 메타데이터 (재현성)
    json_path = tag_dir / f"{args.industry}_{args.model}_alpha{int(args.alpha*100)}.json"
    meta = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": _git_commit(),
        "args": vars(args),
        "kpi": {
            "MAPE": mape,
            "Coverage": coverage,
            "DFR": dfr,
            "OOR": oor,
            "N": int(len(result_df)),
        },
        "records": records,
    }
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(f"\n✓ 결과 저장:")
    print(f"  CSV  : {csv_path}")
    print(f"  JSON : {json_path}")


if __name__ == "__main__":
    main()
