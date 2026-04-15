"""
agent_v2/src/config.py — 설정 중앙 관리

[용도]
    - 모델 이름, 최대 반복 횟수, 경로 화이트리스트 등 상수 일괄 관리
    - Phase 1~2에서 쓰이는 최소 설정만. Phase 3 이후 RAG·Memory 설정 추가 예정.
"""

from __future__ import annotations

from pathlib import Path                                  # 프로젝트 루트 탐색


# ════════════════════════════════════════════════════════════════
# 프로젝트 루트 — agent_v2/src/config.py 기준 2단계 상위
# ════════════════════════════════════════════════════════════════
_THIS = Path(__file__).resolve()
AGENT_V2_ROOT = _THIS.parent.parent                       # code_v2/agent_v2/
CODE_V2_ROOT = AGENT_V2_ROOT.parent                       # code_v2/ — 단일 루트
PROJECT_ROOT = CODE_V2_ROOT                               # 별칭 (구 코드 호환용)


# ════════════════════════════════════════════════════════════════
# Claude 모델 설정
# ════════════════════════════════════════════════════════════════
# Haiku: 저렴하고 빠름, 대부분 대화에 충분
# Sonnet: 복잡한 추론·CoT 필요 시 (Phase 6에서 선택적)
# Opus:   극단적 난이도만 (비용 큼)
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
CHEAP_MODEL = "claude-haiku-4-5-20251001"                 # verifier 등 보조 용도
SMART_MODEL = "claude-sonnet-4-6"                         # 깊은 추론 필요 시


# ════════════════════════════════════════════════════════════════
# Tool calling 루프 안전장치
# ════════════════════════════════════════════════════════════════
# Claude가 tool → tool → tool … 무한 루프 빠지지 않도록 상한 설정
MAX_TOOL_ITER = 8                                         # 한 턴 내 tool 호출 최대 횟수


# ════════════════════════════════════════════════════════════════
# 출력 토큰 상한
# ════════════════════════════════════════════════════════════════
# Phase 3(해석 대화) 에서 Claude 답변이 절단되는 일을 방지.
# Haiku 4.5 의 출력 상한은 8192 토큰 — 4096 은 절반이지만 보고서급 장문 답변을
# 여유 있게 수용. 실사용분만 과금되므로 버퍼를 크게 잡아도 평균 비용은 거의 불변.
#   - 1024 : 짧은 QA 전용 (초기값 너무 작아 지양)
#   - 2048 : 이전 기본값 — 보고서 인용 시 자주 절단 보고됨
#   - 4096 : ⭐ 현재 기본값
#   - 8192 : Haiku 4.5 상한, 극단적 장문 요약 시
MAX_OUTPUT_TOKENS_DIALOGUE = 4096


# ════════════════════════════════════════════════════════════════
# 격리 화이트리스트 — 읽기 허용 경로 (Q1=C 준수)
# ════════════════════════════════════════════════════════════════
# agent_v2 가 읽어도 되는 프로젝트 경로 목록.
# 각 tool은 사용자가 제공한 path가 이 목록에 포함되는지 검증해야 한다.
ALLOWED_READ_PATHS: list[Path] = [
    CODE_V2_ROOT / "logs" / "plans",                      # Phase A가 남긴 Plan 로그
    CODE_V2_ROOT / "logs" / "backtests",                  # 백테스팅 결과
    CODE_V2_ROOT / "paper_v2",                            # 초록·아키텍처·함수 명세
    CODE_V2_ROOT / "references",                          # 학술 레퍼런스
    CODE_V2_ROOT / "data" / "processed",                  # 요약 상수 JSON
    CODE_V2_ROOT / "README.md",                           # code_v2 사용법 (단일 파일)
]


def is_path_allowed(p: Path) -> bool:
    """경로 p가 읽기 허용 화이트리스트에 포함되는지 검증 (path traversal 차단)."""
    try:
        # resolve로 심볼릭링크·상대경로 정규화 → 화이트리스트와 실제 비교
        resolved = p.resolve()
        for allowed in ALLOWED_READ_PATHS:
            try:
                # is_relative_to는 Python 3.9+: resolved가 allowed 하위인지
                resolved.relative_to(allowed.resolve())
                return True
            except ValueError:
                # 하위 아님 — 다음 allowed 경로 확인
                continue
        return False
    except Exception:
        return False


# ════════════════════════════════════════════════════════════════
# 메모리 경로 (Phase 4에서 본격 사용, Phase 1에서는 디렉터리만 존재)
# ════════════════════════════════════════════════════════════════
MEMORY_DIR = AGENT_V2_ROOT / "data" / "memory"
SESSION_MEMORY_DIR = MEMORY_DIR / "session"
PERSISTENT_MEMORY_DIR = MEMORY_DIR / "persistent"


# ════════════════════════════════════════════════════════════════
# 로그·지식인덱스 경로
# ════════════════════════════════════════════════════════════════
KNOWLEDGE_INDEX_DIR = AGENT_V2_ROOT / "data" / "knowledge_index"
LOGS_PLANS_DIR = PROJECT_ROOT / "logs" / "plans"          # code_v2가 쓰는 경로 — 읽기만
