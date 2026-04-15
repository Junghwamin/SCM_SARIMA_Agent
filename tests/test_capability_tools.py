"""
tests/test_capability_tools.py — Phase 1 메타데이터 tool 동작 검증

[목적]
    capability_list 와 capability_describe 가:
      1) FUNCTION_REGISTRY 스캔으로 5개 함수를 정확히 노출
      2) Pydantic 입력 모델의 필드 스펙(이름·타입·required·description) 추출
      3) 실제 함수를 호출하지 않음 (격리 핵심 — 데이터 I/O 0)

[왜 중요한가]
    Phase 1 의 "read-only 메타 레이어" 주장은 이 두 tool 의 행동에 전적으로
    의존한다. 회귀 테스트가 없으면 누군가 capability_*.run() 안에서 실제
    함수를 호출해버리면 격리가 조용히 깨진다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import pytest

from agent_v2.src.tools.capability import (
    CapabilityListTool,
    CapabilityDescribeTool,
)


# ─────────── capability_list ───────────

def test_list_enumerates_all_registered_functions():
    """현재 FUNCTION_REGISTRY 의 5개 함수를 모두 노출해야 함."""
    result = CapabilityListTool().run()
    assert result.is_error is False
    payload = json.loads(result.content)
    names = {item["name"] for item in payload["tools"]}
    assert names == {
        "f_demand",
        "f_production_trend",
        "f_capacity",
        "f_min_production",
        "f_report",
    }
    assert payload["count"] == 5


def test_list_items_have_summary_line():
    """각 항목에 'name' 과 'summary' 키가 있고, summary 는 비어있지 않아야 함."""
    result = CapabilityListTool().run()
    payload = json.loads(result.content)
    for item in payload["tools"]:
        assert "name" in item and "summary" in item
        assert item["summary"].strip() != ""


def test_list_does_not_invoke_underlying_functions():
    """⭐ 격리의 핵심 — capability_list 실행이 실제 Layer 2 함수를 호출하지 않아야 함."""
    # src.functions 의 각 함수를 감시 — 호출되면 테스트 실패
    with patch("src.functions.f_demand.f_demand") as spy_demand, \
         patch("src.functions.f_capacity.f_capacity") as spy_cap, \
         patch("src.functions.f_min_production.f_min_production") as spy_min:
        CapabilityListTool().run()
        spy_demand.assert_not_called()
        spy_cap.assert_not_called()
        spy_min.assert_not_called()


# ─────────── capability_describe ───────────

def test_describe_f_demand_returns_full_input_spec():
    """f_demand 의 DemandInput 필드 전체를 추출해야 함."""
    result = CapabilityDescribeTool().run(name="f_demand")
    assert result.is_error is False
    payload = json.loads(result.content)
    assert payload["name"] == "f_demand"
    assert payload["docstring"]  # 비어있지 않음

    field_names = [f["name"] for f in payload["input_fields"]]
    # DemandInput 의 핵심 필드 — schemas.py 변경 시 이 assertion 도 업데이트
    assert "industry_code" in field_names
    assert "target_period" in field_names
    assert "model" in field_names


def test_describe_field_has_required_type_description_keys():
    """각 필드 스펙이 JSON Schema 풍 4개 키(name/type/required/description)를 모두 갖춤."""
    result = CapabilityDescribeTool().run(name="f_demand")
    payload = json.loads(result.content)
    for field in payload["input_fields"]:
        for key in ("name", "type", "required", "description"):
            assert key in field, f"{field.get('name')} 에 '{key}' 키 누락"


def test_describe_unknown_function_returns_error_with_available_list():
    """존재하지 않는 함수 이름 → is_error=True + 가능한 이름 안내."""
    result = CapabilityDescribeTool().run(name="f_nonexistent")
    assert result.is_error is True
    assert "f_demand" in result.content  # 가능한 이름이 힌트로 포함


def test_describe_empty_name_rejected():
    """빈 name 인자 → 명확한 에러 메시지."""
    result = CapabilityDescribeTool().run(name="")
    assert result.is_error is True
    assert "name" in result.content.lower()


def test_describe_does_not_invoke_underlying_functions():
    """⭐ 격리 — describe 도 실제 함수를 호출하지 않아야 함."""
    with patch("src.functions.f_demand.f_demand") as spy:
        CapabilityDescribeTool().run(name="f_demand")
        spy.assert_not_called()


# ─────────── Tool 스키마 일관성 ───────────

def test_anthropic_schemas_expose_both_tools():
    """to_anthropic_schema() 가 Anthropic API 형식을 정확히 생성."""
    for cls in (CapabilityListTool, CapabilityDescribeTool):
        schema = cls.to_anthropic_schema()
        assert schema["name"] == cls.name
        assert "description" in schema
        assert "input_schema" in schema
        assert schema["input_schema"]["type"] == "object"
