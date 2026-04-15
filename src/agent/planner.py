"""
src/agent/planner.py — Planner (Layer 3, Phase 0 강화 적용)

[Phase 0에서 추가된 5가지 고가치 기법]
    1) Synonym 매핑  — "고무플라스틱 → C22" 등 (synonyms.py)
    2) Few-shot 학습 — 7개 예시를 system/messages에 주입
    3) Prompt caching — system prompt ephemeral cache (90% 비용↓)
    4) Structured output — Anthropic tool_use 강제로 유효 JSON 보장
    5) Clarification — 모호 질의 시 되묻기 (clarification_needed 필드)

[두 가지 Planner 구현]
    - RuleBasedPlanner — synonym 사전 기반. API 키 없어도 작동.
    - LLMPlanner       — Claude + 위 5개 기법.
"""

from __future__ import annotations

import json                                           # LLM 응답·few-shot 파싱
import os                                             # API 키 환경변수
from datetime import datetime, date                    # 기준 날짜
from pathlib import Path                               # 프롬프트·few-shot 파일 경로
from typing import Any                                 # 유연한 Plan dict

from src.agent import synonyms                        # 업종·시간 동의어 매핑


# ════════════════════════════════════════════════════════════════
# 경로 상수 — 이 파일 기준 prompts/ 디렉터리 탐색
# ════════════════════════════════════════════════════════════════

_THIS_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = _THIS_DIR / "prompts"
SYSTEM_PROMPT_PATH = PROMPTS_DIR / "planner_system.md"
FEW_SHOT_PATH = PROMPTS_DIR / "planner_few_shot.json"


def _make_plan_id(slug: str = "plan") -> str:
    """타임스탬프 기반 고유 ID. slug는 의미있는 접두어 (예: 'plan', 'clarif')."""
    return f"{slug}_" + datetime.now().strftime("%Y%m%d_%H%M%S")


# ════════════════════════════════════════════════════════════════
# RuleBasedPlanner — synonyms 모듈 기반 폴백
# ════════════════════════════════════════════════════════════════

class RuleBasedPlanner:
    """동의어 사전 기반. API 키 없어도 작동 보장."""

    def plan(self, user_query: str) -> dict[str, Any]:
        """자연어 질의 → Plan DAG."""

        q = user_query.strip()

        # synonyms 모듈로 핵심 파라미터 추출 — 모든 매핑 로직 중앙 집중
        industry_code = synonyms.detect_industry(q)
        target_period = synonyms.detect_period(q)
        alpha = synonyms.detect_alpha(q)
        include_trend = synonyms.wants_trend(q)
        uptime_override = synonyms.wants_capacity_override(q)

        plan_id = _make_plan_id()

        # f_capacity args — override가 있으면 조건부 포함
        capacity_args: dict[str, Any] = {
            "kamp_params_path": "data/processed/kamp_capacity_params.json",
            "planned_hours_per_month": 160.0,
        }
        if uptime_override is not None:
            capacity_args["uptime_ratio_override"] = uptime_override

        # DAG 조립 (표준 4-5 step)
        dag: list[dict[str, Any]] = [
            {
                "step": 1,
                "function": "f_demand",
                "args": {
                    "industry_code": industry_code,
                    "target_period": target_period,
                    # METHODOLOGY.md §3 — 120개월(10 seasonal cycles) 기본
                    "lookback_months": 120,
                    "confidence_level": alpha,
                    # SARIMA 기본 + 개입분석 활성 (METHODOLOGY.md §4~§5)
                    "model": "sarima",
                    "handle_outliers": "intervention",
                    "intervention_start": "2020-03",
                    "intervention_end": "2021-06",
                },
                "output_var": "demand_result",
            },
            {
                "step": 2,
                "function": "f_capacity",
                "args": capacity_args,
                "output_var": "capacity_result",
            },
        ]

        next_step = 3
        if include_trend:
            dag.append({
                "step": next_step,
                "function": "f_production_trend",
                "args": {"industry_code": industry_code, "lookback_months": 12},
                "output_var": "trend_result",
            })
            next_step += 1

        dag.append({
            "step": next_step,
            "function": "f_min_production",
            "args": {
                "demand": "$demand_result",
                "capacity": "$capacity_result",
                "alpha": alpha,
                "index_to_unit_scale": 1.0,
            },
            "output_var": "min_prod_result",
        })
        next_step += 1

        report_args: dict[str, Any] = {
            "demand": "$demand_result",
            "capacity": "$capacity_result",
            "recommendation": "$min_prod_result",
            "query_echo": user_query,
            "plan_id": plan_id,
        }
        if include_trend:
            report_args["production_trend"] = "$trend_result"

        dag.append({
            "step": next_step,
            "function": "f_report",
            "args": report_args,
            "output_var": "final_report",
        })

        return {
            "plan_id": plan_id,
            "user_query": user_query,
            "planner": "rule_based",
            "detected": {                               # 디버깅 편의 메타
                "industry_code": industry_code,
                "target_period": target_period,
                "alpha": alpha,
                "include_trend": include_trend,
                "uptime_override": uptime_override,
            },
            "dag": dag,
        }


# ════════════════════════════════════════════════════════════════
# LLMPlanner — Phase 0의 5가지 기법 모두 적용
# ════════════════════════════════════════════════════════════════

# Anthropic Tool 스키마 — structured output 강제에 사용
# 모델은 이 tool을 "반드시 호출"하므로 스키마를 벗어난 출력이 불가능
_PLAN_TOOL_SCHEMA: dict[str, Any] = {
    "name": "emit_plan_dag",
    "description": "사용자 질의에 대한 함수 호출 DAG을 emit한다.",
    "input_schema": {
        "type": "object",
        "properties": {
            # 일반 Plan 경로
            "plan_id": {"type": "string", "description": "고유 식별자 (예: plan_c22_2026_03)"},
            "user_query": {"type": "string"},
            "dag": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "integer"},
                        "function": {
                            "type": "string",
                            "enum": ["f_demand", "f_production_trend", "f_capacity",
                                     "f_min_production", "f_report"],
                        },
                        "args": {"type": "object"},
                        "output_var": {"type": "string"},
                    },
                    "required": ["step", "function", "args", "output_var"],
                },
            },
            # 모호 질의 → 되묻기 경로
            "clarification_needed": {"type": "boolean",
                "description": "질의가 모호해 되묻기가 필요하면 true"},
            "question": {"type": "string",
                "description": "사용자에게 던질 되묻기 질문"},
        },
        # 2중 방어 중 1차 — 스키마 레벨에서 "dag 또는 clarification_needed 중 하나는 반드시"
        # anyOf 로 선언해 LLM이 둘 다 누락한 불완전 출력을 emit하지 못하게 유도.
        # (Anthropic이 이 제약을 엄격히 강제하진 않지만 프롬프트 힌트 역할은 함)
        "anyOf": [
            {"required": ["dag"]},
            {"required": ["clarification_needed"]},
        ],
    },
}


class LLMPlanner:
    """Claude 기반 Planner + Phase 0 강화.

    [Phase 0 5가지 기법 적용 지점]
        1. synonyms.* → system prompt에 매핑 테이블 주입 (prompts/planner_system.md 내)
        2. few-shot  → prompts/planner_few_shot.json을 messages에 prepend
        3. caching   → system의 cache_control: ephemeral
        4. structured→ tools + tool_choice로 emit_plan_dag 강제
        5. clarify   → 모델이 clarification_needed=True 반환 시 별도 경로
    """

    def __init__(self) -> None:
        # .env에서 로드됐거나 셸 export된 키
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        # LLM 실패 시 폴백 (synonym 기반)
        self._fallback = RuleBasedPlanner()

        # 프롬프트·예시는 init 시점에 1회 로드 — 매 호출 I/O 반복 회피
        self._system_prompt = self._load_system_prompt()
        self._few_shot_messages = self._load_few_shot_messages()

    # ─────────── 프롬프트 로딩 ───────────

    def _load_system_prompt(self) -> str:
        """planner_system.md 로드. 런타임 오늘 날짜 주입."""
        raw = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        # {오늘 날짜}} placeholder 주입 — 상대 시간 표현("다음달") 해석 기준점
        today_str = date.today().isoformat()
        return raw.replace("[런타임에 주입]", today_str)

    def _load_few_shot_messages(self) -> list[dict[str, Any]]:
        """planner_few_shot.json → Anthropic messages 포맷으로 변환.

        각 예시는 (user message) + (assistant tool_use message) 한 쌍이 된다.
        이렇게 주입하면 모델은 "이런 질의엔 이 tool을 이 스키마로 호출한다"는
        패턴을 자연스럽게 학습.
        """
        if not FEW_SHOT_PATH.exists():
            return []                                   # 없으면 빈 리스트로 계속 동작

        data = json.loads(FEW_SHOT_PATH.read_text(encoding="utf-8"))
        messages: list[dict[str, Any]] = []

        # 각 example마다 user → assistant(tool_use) 두 메시지 생성
        for idx, ex in enumerate(data.get("examples", [])):
            user_msg = {
                "role": "user",
                "content": ex["user"],
            }
            # assistant는 "tool_use" content block으로 emit_plan_dag를 호출한 것으로 가장
            assistant_msg = {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_example_{idx}",   # few-shot 가상 ID
                        "name": "emit_plan_dag",
                        "input": ex["assistant_tool_call"],
                    }
                ],
            }
            # 다음 예시로 넘어가려면 tool_result를 흉내내주는 것이 Anthropic 규약
            # 간단히 "ok"로 마킹 — 실제 실행은 본 체인 밖
            tool_result_msg = {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_example_{idx}",
                        "content": "ok",
                    }
                ],
            }
            messages.extend([user_msg, assistant_msg, tool_result_msg])

        return messages

    # ─────────── 메인 API ───────────

    def plan(self, user_query: str) -> dict[str, Any]:
        """자연어 질의 → Plan DAG (또는 clarification)."""

        # 키 없으면 즉시 폴백 — Phase 0의 모든 기법은 LLM 경로에만 유효
        if not self.api_key:
            return self._fallback.plan(user_query)

        # Anthropic SDK 지연 import — 미설치 환경에서도 모듈 로딩 가능
        try:
            from anthropic import Anthropic
        except ImportError:
            return self._fallback.plan(user_query)

        try:
            client = Anthropic(api_key=self.api_key)

            # system prompt는 리스트 블록으로 구성하여 cache_control 적용
            # Anthropic 문서: 블록 형태 system 에서만 cache_control 지정 가능
            system_blocks = [
                {
                    "type": "text",
                    "text": self._system_prompt,
                    # ephemeral 캐싱 — 5분 TTL, 동일 system 재사용 시 90% 할인
                    "cache_control": {"type": "ephemeral"},
                }
            ]

            # few-shot + 현재 user 질의로 messages 구성
            # 앞부분(few-shot)이 길지만 cache_control은 system에만 적용됨
            messages = list(self._few_shot_messages)    # 복사 — 매 호출마다 일정 유지
            messages.append({"role": "user", "content": user_query})

            # tool_choice로 emit_plan_dag 강제 호출 — 모델이 반드시 구조화 JSON emit
            # max_tokens 4096 : 3개 모델 × 8개월 같은 대규모 DAG(24+ steps)도 절단 없이 수용.
            # Haiku 4.5 의 상한은 8192 — 실사용분만 과금되므로 버퍼 넉넉히 확보.
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=4096,
                system=system_blocks,
                messages=messages,
                tools=[_PLAN_TOOL_SCHEMA],
                tool_choice={"type": "tool", "name": "emit_plan_dag"},
            )

            # 응답에서 tool_use 블록 추출
            plan_obj = self._extract_tool_input(response)

            # Clarification 경로 — 모델이 모호함을 보고한 경우
            if plan_obj.get("clarification_needed"):
                return {
                    "plan_id": _make_plan_id("clarif"),
                    "user_query": user_query,
                    "planner": "llm",
                    "clarification_needed": True,
                    "question": plan_obj.get("question", "질의가 불명확합니다."),
                    "dag": [],                          # 빈 DAG — Validator가 우회 처리하게
                }

            # 2중 방어 2차 — 런타임 안전망
            # tool_use 가 잘렸거나(max_tokens 도달), LLM 이 dag/clarification 둘 다 누락한
            # 불완전 출력을 냈을 때: 빈 dict 또는 dag 미존재. 이런 경우 정체불명 예외로
            # Executor 까지 흘리지 말고 "쿼리 분해 필요" clarification 으로 전환.
            dag_value = plan_obj.get("dag")
            stop_reason = getattr(response, "stop_reason", None)
            if not isinstance(dag_value, list) or len(dag_value) == 0:
                detail = (
                    "쿼리가 현재 Planner 가 감당하기에 너무 복잡해 보입니다."
                    if stop_reason == "max_tokens"
                    else "LLM 이 유효한 DAG 를 생성하지 못했습니다."
                )
                return {
                    "plan_id": _make_plan_id("clarif"),
                    "user_query": user_query,
                    "planner": "llm",
                    "clarification_needed": True,
                    "question": (
                        f"{detail}\n"
                        "다음 중 한 가지로 쪼개서 다시 시도해 주세요:\n"
                        "  · 여러 달(예: 5~12월) → 단일 월로 축소\n"
                        "  · 여러 모델(arima/prophet/moving_avg) → 한 모델씩 개별 실행\n"
                        "  · FUNCTION_REGISTRY 밖 요청(그래프 시각화 등) → 현재 미지원"
                    ),
                    "dag": [],
                }

            # 일반 Plan 경로 — plan_id/user_query 자동 보강
            plan_obj.setdefault("plan_id", _make_plan_id())
            plan_obj["user_query"] = user_query
            plan_obj["planner"] = "llm"

            return plan_obj

        except Exception:
            # 어떤 예외든 조용히 폴백 — 운영 안정성 최우선
            return self._fallback.plan(user_query)

    # ─────────── helpers ───────────

    def _extract_tool_input(self, response: Any) -> dict[str, Any]:
        """Anthropic messages API 응답에서 tool_use 블록의 input을 꺼낸다.

        Response 구조:
            response.content: list of content blocks
            - 각 블록은 {type: "text"|"tool_use", ...}
            - tool_use 블록에 .input 필드로 JSON이 들어있음
        """
        for block in response.content:
            # SDK 버전에 따라 block이 dict 또는 객체일 수 있어 양쪽 대응
            block_type = getattr(block, "type", None) or block.get("type")
            if block_type == "tool_use":
                tool_input = getattr(block, "input", None) or block.get("input")
                if isinstance(tool_input, dict):
                    return tool_input
        # tool_use 블록이 없으면 빈 dict — 상위 try/except가 폴백 트리거
        return {}
