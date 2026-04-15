"""
tests/test_registry_mode.py — ToolRegistry(mode=…) 화이트리스트 강제 검증

[목적]
    M4 에서 도입된 '2중 방어'의 2차 방벽 — Phase 별 tool 화이트리스트가
    정확히 강제되는지 확인. 논문 §3.1의 '구조적 격리' 주장을 코드 레벨에서
    실증하는 단위 테스트.

[커버하는 주장]
    1) Phase 1 mode 에서는 capability_* tool 만 노출
    2) Phase 3 mode 에서는 plan_log_read 만 노출
    3) 미등록 tool 이름 dispatch 시 is_error=True + 이름 목록 안내
    4) anthropic_schemas() 가 노출된 tool 만 포함 (교차 누출 금지)
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import pytest

from agent_v2.src.tools.registry import ToolRegistry


# ─────────── mode="phase1" ───────────

def test_phase1_exposes_exactly_capability_tools():
    """Phase 1 은 메타데이터 read-only tool 2개만."""
    reg = ToolRegistry(mode="phase1")
    assert reg.names() == ["capability_describe", "capability_list"]


def test_phase1_does_not_expose_plan_log_read():
    """Phase 1 에서 plan_log_read 가 절대 노출되지 않아야 함 — 격리 위반 차단."""
    reg = ToolRegistry(mode="phase1")
    assert reg.get("plan_log_read") is None


def test_phase1_schemas_match_tool_set():
    """Anthropic API 로 전달될 스키마가 phase1 tool 집합과 정확히 일치."""
    reg = ToolRegistry(mode="phase1")
    schema_names = {s["name"] for s in reg.anthropic_schemas()}
    assert schema_names == {"capability_list", "capability_describe"}


# ─────────── mode="phase3" (기본) ───────────

def test_phase3_default_exposes_plan_log_read():
    """mode 미지정 시 phase3 가 기본 — 기존 동작 유지."""
    reg = ToolRegistry()  # 기본값
    assert reg.names() == ["plan_log_read"]


def test_phase3_does_not_expose_capability_tools():
    """Phase 3 에서 capability_* 가 노출되면 탐색 단계와 경계가 무너짐."""
    reg = ToolRegistry(mode="phase3")
    assert reg.get("capability_list") is None
    assert reg.get("capability_describe") is None


# ─────────── dispatch 방어 ───────────

def test_dispatch_unknown_tool_returns_error_with_allowed_list():
    """미등록 tool 호출 시 is_error=True + 허용 목록 안내."""
    reg = ToolRegistry(mode="phase1")
    result = reg.dispatch("malicious_tool", {})
    assert result.is_error is True
    # 에러 메시지에 '현재 허용된 이름' 이 포함되어야 디버깅 용이
    assert "capability_list" in result.content
    assert "capability_describe" in result.content


def test_cross_mode_dispatch_blocked():
    """Phase 1 레지스트리로 phase3 tool(plan_log_read) 호출 시도 → 차단."""
    reg = ToolRegistry(mode="phase1")
    result = reg.dispatch("plan_log_read", {"plan_id": "anything"})
    assert result.is_error is True


# ─────────── mode 속성 보존 ───────────

def test_mode_attribute_reflects_init_arg():
    """mode 속성이 init 인자를 보존 — 디버깅·로깅에서 참조."""
    assert ToolRegistry(mode="phase1").mode == "phase1"
    assert ToolRegistry(mode="phase3").mode == "phase3"
    assert ToolRegistry().mode == "phase3"
