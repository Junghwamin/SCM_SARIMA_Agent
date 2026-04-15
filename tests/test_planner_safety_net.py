"""
tests/test_planner_safety_net.py — LLMPlanner 3중 방어 검증 (M4)

[검증 대상]
    M4 에서 도입된 Planner 3중 방어가 실제로 Validator 오류 전파를 막는지:
      1) _PLAN_TOOL_SCHEMA 에 anyOf 스키마 제약 존재
      2) max_tokens 가 4096 으로 상향 (큰 DAG 절단 방지)
      3) tool_use 가 빈 dict / dag 누락으로 돌아오면 clarification 으로 전환
      4) stop_reason 에 따라 사용자 안내 문구가 달라짐

[전략]
    실제 Anthropic API 호출 없이 unittest.mock 으로 응답을 조작.
    LLMPlanner 의 api_key 체크만 우회하면 나머지 로직은 deterministic.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import pytest

from src.agent.planner import LLMPlanner, _PLAN_TOOL_SCHEMA


# ─────────── 1) 스키마 검증 ───────────

def test_schema_enforces_any_of_dag_or_clarification():
    """스키마 레벨 방어 — anyOf 로 'dag 또는 clarification_needed' 최소 하나 강제."""
    schema = _PLAN_TOOL_SCHEMA["input_schema"]
    assert "anyOf" in schema
    required_sets = [set(item.get("required", [])) for item in schema["anyOf"]]
    assert {"dag"} in required_sets
    assert {"clarification_needed"} in required_sets


def test_schema_function_enum_covers_registered_functions():
    """DAG step.function 은 FUNCTION_REGISTRY 의 5개로 제한되어야 함."""
    dag_items = _PLAN_TOOL_SCHEMA["input_schema"]["properties"]["dag"]["items"]
    func_enum = set(dag_items["properties"]["function"]["enum"])
    assert func_enum == {
        "f_demand",
        "f_production_trend",
        "f_capacity",
        "f_min_production",
        "f_report",
    }


# ─────────── 2~4) 런타임 안전망 ───────────

def _build_planner_with_mocked_client(content_block_input, stop_reason="end_turn"):
    """LLMPlanner 를 만들고 Anthropic 클라이언트를 mock 으로 교체한다.

    content_block_input : LLM 이 tool_use 블록에서 emit 한 dict (빈 dict·부분 dict 등)
    stop_reason         : 'end_turn' / 'max_tokens' 시나리오 분기
    """
    planner = LLMPlanner()
    planner.api_key = "fake-key-for-test"  # api_key 체크 우회

    # 가짜 tool_use 블록
    fake_block = MagicMock()
    fake_block.type = "tool_use"
    fake_block.input = content_block_input

    fake_response = MagicMock()
    fake_response.content = [fake_block]
    fake_response.stop_reason = stop_reason

    return planner, fake_response


def test_empty_tool_use_is_converted_to_clarification():
    """LLM 이 빈 dict 를 emit → Validator 에러 대신 clarification 으로 변환."""
    planner, fake_resp = _build_planner_with_mocked_client({}, stop_reason="end_turn")

    with patch("anthropic.Anthropic") as AnthropicClass:
        AnthropicClass.return_value.messages.create.return_value = fake_resp
        out = planner.plan("3개 모델 × 8개월 비교")

    assert out["clarification_needed"] is True
    assert out["dag"] == []
    assert out["planner"] == "llm"
    # 사용자 쪼개기 힌트가 포함되어야 함
    assert "쪼개서" in out["question"] or "나눠" in out["question"]


def test_max_tokens_truncation_produces_distinct_guidance():
    """stop_reason='max_tokens' 일 때, 일반 누락과 다른 '복잡해 보입니다' 메시지."""
    planner, fake_resp = _build_planner_with_mocked_client({}, stop_reason="max_tokens")

    with patch("anthropic.Anthropic") as AnthropicClass:
        AnthropicClass.return_value.messages.create.return_value = fake_resp
        out = planner.plan("매우 큰 DAG 요구")

    assert out["clarification_needed"] is True
    # max_tokens 분기의 특징적 문구
    assert "복잡" in out["question"]


def test_missing_dag_with_other_keys_also_triggers_safety_net():
    """dag 가 아예 없는 부분 응답도 안전망으로 포획."""
    partial = {"plan_id": "plan_broken", "user_query": "test"}
    planner, fake_resp = _build_planner_with_mocked_client(partial)

    with patch("anthropic.Anthropic") as AnthropicClass:
        AnthropicClass.return_value.messages.create.return_value = fake_resp
        out = planner.plan("test query")

    assert out["clarification_needed"] is True
    assert out["dag"] == []


def test_valid_dag_passes_through_unchanged():
    """정상 dag 응답은 안전망을 건드리지 않고 그대로 반환."""
    valid = {
        "dag": [
            {
                "step": 1,
                "function": "f_demand",
                "args": {"industry_code": "C22", "target_period": "2026-07"},
                "output_var": "demand",
            },
        ],
    }
    planner, fake_resp = _build_planner_with_mocked_client(valid)

    with patch("anthropic.Anthropic") as AnthropicClass:
        AnthropicClass.return_value.messages.create.return_value = fake_resp
        out = planner.plan("normal query")

    # clarification_needed 가 없어야 함 (기본값 False/None)
    assert not out.get("clarification_needed")
    assert len(out["dag"]) == 1
    assert out["dag"][0]["function"] == "f_demand"
    assert out["plan_id"]  # 자동 보강됨
    assert out["user_query"] == "normal query"


def test_clarification_from_llm_preserved():
    """LLM 이 명시적으로 clarification_needed=True 를 emit 한 경우도 정상 전달."""
    clarif = {"clarification_needed": True, "question": "업종이 불명확합니다"}
    planner, fake_resp = _build_planner_with_mocked_client(clarif)

    with patch("anthropic.Anthropic") as AnthropicClass:
        AnthropicClass.return_value.messages.create.return_value = fake_resp
        out = planner.plan("unclear query")

    assert out["clarification_needed"] is True
    assert out["question"] == "업종이 불명확합니다"
    assert out["dag"] == []


def test_missing_api_key_falls_back_to_rule_based():
    """api_key 없으면 LLM 경로 건드리지 않고 RuleBasedPlanner 폴백."""
    planner = LLMPlanner()
    planner.api_key = None
    out = planner.plan("C22 2026-03 최소 생산량")  # Rule-based 가 처리 가능한 형태
    assert out["planner"] == "rule_based"
    assert isinstance(out.get("dag"), list)
