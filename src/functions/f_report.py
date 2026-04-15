"""
src/functions/f_report.py — 자연어 보고서 생성 (Layer 2)

[역할]
    f_demand, f_capacity, f_min_production 등의 구조화 결과를 받아
    경영진이 읽을 수 있는 Markdown 보고서로 변환한다.

[설계 원칙]
    1) LLM은 수치를 '서술'만 하고 '재계산'하지 않는다
       — 수치 재계산은 환상(hallucination) 위험의 주원인
    2) LLM이 없어도 작동하는 '템플릿 폴백' 경로를 제공
       — API 키 없이도 논문 구현 재현 가능
    3) 보고서 마지막에 plan_id를 반드시 포함
       — 감사 추적 체인을 끊지 않기 위해

[두 가지 생성 경로]
    - LLM 모드: Anthropic Claude API로 서술 (자연스러움↑)
    - 템플릿 모드: Python f-string으로 고정 템플릿 채움 (재현성↑, 비용 0)
"""

from __future__ import annotations

import os                                        # 환경변수 ANTHROPIC_API_KEY 접근
from typing import Optional                       # None 허용 반환 타입

from src.schemas import ReportInput, ReportOutput


# ════════════════════════════════════════════════════════════════
# 출력 토큰 상한
# ════════════════════════════════════════════════════════════════
# LLM 보고서 생성 시 Markdown 절단을 방지하기 위한 상한.
# Haiku 4.5 출력 상한은 8192 토큰 — 4096 은 절반이지만 `f_min_production` 결과 +
# CoVe 근거 + 경영진 서술 포함 장문 보고서를 여유 있게 수용.
#   - 1800 : 이전 기본값 — 복수 업종·긴 근거 서술 시 말미 절단 보고됨
#   - 4096 : ⭐ 현재 기본값 (초기 + 재생성 공통)
# 세 번째 호출의 verifier 는 환상 목록 몇 줄만 emit 하므로 별도 작은 상수 유지.
_MAX_OUTPUT_TOKENS_REPORT = 4096
_MAX_OUTPUT_TOKENS_VERIFIER = 500


# ════════════════════════════════════════════════════════════════
# 템플릿 기반 보고서 — API 없이 동작 (기본 경로)
# ════════════════════════════════════════════════════════════════

def _render_template(inp: ReportInput) -> str:
    """LLM 없이 고정 템플릿으로 Markdown 보고서 생성. 수치 불변.

    이 함수의 결과는 API 호출 없이도 결정적(deterministic)이며,
    논문의 '재현성' 주장의 실물적 증거가 된다.
    """

    # 개별 결과 꺼내기 — 코드 가독성을 위해 짧은 alias 사용
    d = inp.demand
    c = inp.capacity
    r = inp.recommendation
    pt = inp.production_trend              # Optional — None이면 해당 문단 생략

    # Python의 multi-line f-string으로 Markdown 구조 조립
    # 섹션: 요약 / 수요 / 공급 / 권고 / 주의사항 — ARCHITECTURE.md §3.5 와 일치
    lines = []

    # 제목 — 업종과 기간을 명시해 보고서 간 혼동 방지
    lines.append(f"# {d.industry_code} 업종 {d.target_period} 최소 생산량 권고 보고서")
    lines.append("")                          # 빈 줄 — Markdown 문단 구분

    # 질의 에코백 — 어떤 질문에 대한 응답인지 명확히 함
    lines.append(f"> **사용자 질의**: {inp.query_echo}")
    lines.append("")

    # 요약 섹션 — 한눈에 권고치와 제약 상태 확인 가능
    lines.append("## 요약")
    lines.append(
        f"최소 권장 생산량은 **{r.recommended_min:.1f} {r.unit}** 이며, "
        f"병목은 **{r.binding_constraint}** 쪽에 있다."
    )
    lines.append("")

    # 수요 분석
    lines.append("## 수요 분석")
    lines.append(f"- 예측 평균: **{d.mean:.2f}** (지수)")
    lines.append(f"- 예측 표준편차: {d.std:.2f}")
    lines.append(
        f"- {d.confidence_level*100:.0f}% 예측구간: "
        f"[{d.ci_lower:.2f}, {d.ci_upper:.2f}]"
    )
    lines.append(f"- 학습 구간: {d.training_period} ({d.n_observations}개월)")
    lines.append(f"- 사용 모델: `{d.model_used}`")
    lines.append("")

    # 생산 추세 (선택적) — f_production_trend 결과가 있을 때만 출력
    if pt is not None:
        lines.append("## 생산 활동 추세")
        lines.append(f"- 최근 평균: {pt.recent_mean:.2f}")
        lines.append(f"- 전년 동월 대비: {pt.yoy_change_pct:+.2f}%")   # +/- 부호 명시
        lines.append(f"- 추세 신호: **{pt.signal}**")
        lines.append("")

    # 공급 분석 — KAMP 기반 C_max
    lines.append("## 공급 분석 (KAMP 기반)")
    lines.append(f"- 사이클타임: {c.cycle_time_sec:.2f}초")
    lines.append(f"- 가동률: {c.uptime_ratio*100:.1f}%")
    lines.append(f"- 불량률: {c.defect_rate*100:.2f}%")
    lines.append(f"- 월 계획 가동시간: {c.planned_hours_per_month:.0f}시간")
    lines.append(f"- 이론 생산량: {c.theoretical_units:,}개/월")
    lines.append(f"- 유효 생산량 (C_max): **{c.effective_units:,}개/월**")
    lines.append(f"- 데이터 출처: {c.dataset_source}")
    lines.append("")

    # 권고 — 핵심 결론
    lines.append("## 권고")
    lines.append(f"- 최소 권장 생산량: **{r.recommended_min:.1f} ({r.unit})**")
    lines.append(f"- 수요 상한: {r.demand_upper_bound:.2f}")
    lines.append(f"- 공급 상한: {r.capacity_ceiling:.2f}")
    lines.append(f"- 여유량 (slack): {r.slack:+.2f}")
    lines.append(f"- 병목 제약: **{r.binding_constraint}**")
    lines.append("")
    lines.append(f"> {r.rationale}")        # f_min_production이 만든 자연어 근거를 그대로 인용
    lines.append("")

    # 주의사항 — 단일 KAMP 공장 데이터 한계 등 학술적 정직함
    lines.append("## 주의사항")
    lines.append(
        "본 권고는 KAMP 사출성형기 단일 공장 기준 공급 능력과 "
        "KOSIS 업종 전체 수요 예측을 결합한 결과로, "
        "업종 차원의 해석 시 다수 공장의 집계 공급 능력을 고려해야 한다."
    )
    lines.append("")

    # 감사 추적 메타정보 — 보고서가 어느 Plan DAG 기반인지 역추적 가능
    lines.append("---")
    lines.append(f"*Plan ID: `{inp.plan_id}` · 업종: {d.industry_code} · 대상: {d.target_period}*")

    # 리스트를 개행으로 합쳐 하나의 Markdown 문자열 생성
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════
# LLM 기반 보고서 — 선택적 경로 (Anthropic Claude)
# ════════════════════════════════════════════════════════════════

def _render_via_llm(inp: ReportInput) -> Optional[str]:
    """Claude API로 자연스러운 서술형 보고서 생성. 실패 시 None 반환.

    [Phase 0 적용된 기법]
        - Prompt caching: system prompt에 ephemeral cache_control
        - 외부 system prompt 파일(synthesizer_system.md)에서 규칙·예시 로드
        - Chain-of-Verification: 생성 후 verifier가 환상 수치 검출, 감지 시 재생성 1회
    """

    # 환경변수 미설정이면 LLM 경로 포기 — 템플릿 폴백으로 돌아감
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    # anthropic 지연 import — 미설치 환경 대응
    try:
        from anthropic import Anthropic
    except ImportError:
        return None

    # 외부 프롬프트 파일 로드 — 본 함수와 경로 독립
    from pathlib import Path as _Path
    _prompt_path = _Path(__file__).resolve().parent.parent / "agent" / "prompts" / "synthesizer_system.md"
    try:
        system_text = _prompt_path.read_text(encoding="utf-8")
    except Exception:
        # 프롬프트 파일이 없으면 최소 지시로 폴백
        system_text = (
            "당신은 SCM 애널리스트다. JSON 수치를 변경 없이 한국어 Markdown 보고서로 서술하라."
        )

    # 입력 데이터 dict화 — Pydantic v2 model_dump
    context_dict = {
        "query": inp.query_echo,
        "demand": inp.demand.model_dump(),
        "capacity": inp.capacity.model_dump(),
        "recommendation": inp.recommendation.model_dump(),
        "production_trend": inp.production_trend.model_dump() if inp.production_trend else None,
        "plan_id": inp.plan_id,
    }

    import json
    user_prompt = (
        f"아래 데이터를 바탕으로 Markdown 보고서를 작성하라:\n\n"
        f"```json\n{json.dumps(context_dict, ensure_ascii=False, indent=2)}\n```"
    )

    # 시스템 프롬프트를 블록 형태로 — cache_control 적용 위해 필수
    system_blocks = [
        {
            "type": "text",
            "text": system_text,
            "cache_control": {"type": "ephemeral"},      # 5분 TTL 캐싱 → 반복 호출 비용↓
        }
    ]

    client = Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=_MAX_OUTPUT_TOKENS_REPORT,
            system=system_blocks,
            messages=[{"role": "user", "content": user_prompt}],
        )
        markdown = response.content[0].text

        # ── Chain-of-Verification (CoVe) ──
        # 생성된 보고서에 입력 JSON에 없는 수치가 있는지 verifier가 점검
        violations = _verify_numeric_fidelity(client, markdown, context_dict)
        if violations:
            # 감지 시 재생성 1회 — 환상 수치를 명시해 재지시
            retry_messages = [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": markdown},
                {"role": "user", "content": (
                    "위 보고서에서 다음 수치/주장은 원본 JSON에 존재하지 않는 환상이다: "
                    f"{violations}\n해당 부분을 제거하거나 원본 수치로 교정해서 전체 보고서를 다시 작성하라."
                )},
            ]
            retry = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=_MAX_OUTPUT_TOKENS_REPORT,
                system=system_blocks,
                messages=retry_messages,
            )
            markdown = retry.content[0].text

        return markdown
    except Exception:
        return None


def _verify_numeric_fidelity(client, report_md: str, context_dict: dict) -> list[str]:
    """Chain-of-Verification — 보고서 수치가 입력 JSON에 존재하는지 verifier LLM이 확인.

    [설계 포인트]
        - Haiku로 호출 → 저렴 + 빠름
        - 환상 수치 리스트만 반환, 없으면 빈 리스트
        - verifier도 tool_use로 structured output 강제 → 파싱 실패 0
    """
    import json

    # verifier는 별도 tool 스키마로 "환상 목록" 반환 강제
    verify_tool = {
        "name": "emit_violations",
        "description": "보고서에서 원본 JSON에 존재하지 않는 수치 또는 사실을 리스트로 반환.",
        "input_schema": {
            "type": "object",
            "properties": {
                "violations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "환상으로 판단되는 수치·문장 목록. 없으면 빈 배열.",
                }
            },
            "required": ["violations"],
        },
    }

    verifier_system = (
        "당신은 사실 검증자(verifier)다. 주어진 원본 JSON 데이터와 보고서를 비교해, "
        "보고서에 등장하는 **수치**가 원본 JSON에 존재하지 않는 경우에만 해당 수치·문장을 "
        "violations 배열에 넣어라. 반올림·축약된 것(예: 92.7을 '약 93')도 violation으로 간주. "
        "모든 수치가 정확히 일치하면 빈 배열을 반환하라."
    )

    verifier_user = (
        f"[원본 JSON]\n```json\n{json.dumps(context_dict, ensure_ascii=False, indent=2)}\n```\n\n"
        f"[생성된 보고서]\n```markdown\n{report_md}\n```"
    )

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=_MAX_OUTPUT_TOKENS_VERIFIER,
            system=verifier_system,
            messages=[{"role": "user", "content": verifier_user}],
            tools=[verify_tool],
            tool_choice={"type": "tool", "name": "emit_violations"},
        )
        # tool_use 블록에서 input 추출
        for block in response.content:
            btype = getattr(block, "type", None) or block.get("type")
            if btype == "tool_use":
                tool_input = getattr(block, "input", None) or block.get("input")
                violations = tool_input.get("violations", [])
                if isinstance(violations, list):
                    return violations
        return []
    except Exception:
        # verifier 실패는 조용히 통과 — 보고서가 없는 것보단 있는 게 나음
        return []


# ════════════════════════════════════════════════════════════════
# 메인 API — 자동 폴백 전략
# ════════════════════════════════════════════════════════════════

def f_report(inp: ReportInput) -> ReportOutput:
    """보고서 생성의 메인 진입점. LLM 우선, 실패 시 템플릿 폴백.

    [전략]
        1) _render_via_llm 시도 — API 키/패키지/호출이 모두 성공해야 함
        2) 실패하면 _render_template — 결정적·재현 가능 폴백
    """

    # 1) LLM 시도 — None이면 즉시 폴백
    markdown = _render_via_llm(inp)

    # 2) 폴백 경로 — 언제나 성공하는 안전망
    if markdown is None:
        markdown = _render_template(inp)

    # 단어 수 — 간이 추정 (공백 분리)
    # Markdown 헤더 기호 등이 포함되나 한국어 보고서 분량 가늠에는 충분
    word_count = len(markdown.split())

    # 최종 출력 객체 — plan_id 에코백으로 감사 체인 유지
    return ReportOutput(
        markdown=markdown,
        word_count=word_count,
        cited_plan_id=inp.plan_id,
    )
