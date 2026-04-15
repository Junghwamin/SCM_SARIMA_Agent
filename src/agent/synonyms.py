"""
src/agent/synonyms.py — 업종·시간 표현 동의어 매핑 (Phase 0)

[역할]
    사용자가 "고무플라스틱", "다음달", "2분기" 같이 자유롭게 쓴 표현을
    시스템 내부 표준값("C22", "2026-04", "2026-05")으로 정규화한다.

[설계 원칙]
    1) LLMPlanner의 시스템 프롬프트에도 이 매핑을 주입 (일관성)
    2) RuleBasedPlanner는 이 매핑을 직접 사용 (API 키 없을 때 폴백)
    3) 공개 확장 가능: KSIC 개정이나 새 분기 표현 발생 시 dict만 갱신
"""

from __future__ import annotations

import re                                                # 정규표현식 매칭
from datetime import date                                 # 현재 날짜 추정
from typing import Optional


# ════════════════════════════════════════════════════════════════
# 업종 동의어 사전
# ════════════════════════════════════════════════════════════════
# 각 키(표준 KSIC 코드)에 매핑되는 자유어 리스트.
# LLM/Rule 양쪽 모두 이 정보를 사용한다.

INDUSTRY_SYNONYMS: dict[str, list[str]] = {
    "C22": [
        "C22", "c22",                                     # 표준 코드
        "고무", "플라스틱", "플라스틱제품", "고무플라스틱",   # 업종명 변형
        "사출성형", "사출", "몰딩",                         # 공정 용어
        "자동차 부품", "자동차부품", "자동차 내장재",         # 실사용 맥락 (본 연구 KAMP 매칭)
        "타이어", "고무제품",                              # 추가 범위
    ],
    "C25": [
        "C25", "c25",
        "금속", "금속가공", "금속제품",
        "프레스", "프레스기", "판금",
        "금속 가공업",
    ],
}


def detect_industry(text: str, default: str = "C22") -> str:
    """자유어 텍스트에서 업종 코드를 추출한다. 매칭 실패 시 default 반환.

    [매칭 우선순위]
        1) 대문자 KSIC 코드 패턴 "C22", "C25" 직접 매칭
        2) INDUSTRY_SYNONYMS 딕셔너리 조회
        3) 매칭 실패 시 default ("C22")
    """
    # 1) 명시적 KSIC 코드 (대소문자 무관)
    m = re.search(r"\b(C2[25])\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 2) 동의어 스캔 — 긴 키워드 먼저 매칭 (예: "고무플라스틱" > "고무")
    #    정확도 향상을 위해 길이 내림차순 정렬
    sorted_synonyms: list[tuple[str, str]] = []
    for code, words in INDUSTRY_SYNONYMS.items():
        for w in words:
            sorted_synonyms.append((w, code))
    sorted_synonyms.sort(key=lambda x: -len(x[0]))       # 긴 것부터

    for word, code in sorted_synonyms:
        # 부분 문자열 매칭 — 한국어 조사가 붙어도("고무플라스틱이") 인식
        if word in text:
            return code

    # 3) 폴백
    return default


# ════════════════════════════════════════════════════════════════
# 시간 표현 매핑
# ════════════════════════════════════════════════════════════════

# 상대적 시간 키워드 → 월 오프셋
RELATIVE_MONTH_OFFSETS: dict[str, int] = {
    "이번달": 0, "이번 달": 0,
    "다음달": 1, "다음 달": 1,
    "다다음달": 2, "다다음 달": 2,
    "지난달": -1, "지난 달": -1,
    "내년": 12,                                           # 같은 월 기준 +12
    "작년": -12,
    "올해": 0,
}

# 분기 → 해당 연도의 대표 월 (분기 중앙)
QUARTER_TO_MONTH: dict[str, int] = {
    "1분기": 2, "q1": 2, "Q1": 2,                         # 1-3월 → 중앙 2월
    "2분기": 5, "q2": 5, "Q2": 5,                         # 4-6월 → 5월
    "3분기": 8, "q3": 8, "Q3": 8,                         # 7-9월 → 8월
    "4분기": 11, "q4": 11, "Q4": 11,                      # 10-12월 → 11월
    "상반기": 3, "하반기": 9,                              # 대표 월
}


def detect_period(
    text: str,
    today: Optional[date] = None,
    default: str = "2026-03",
) -> str:
    """자유어 텍스트에서 "YYYY-MM" 형식 연월을 추출.

    [매칭 우선순위]
        1) "YYYY-MM", "YYYY.MM", "YYYY/MM" — 명시적 날짜
        2) "YYYY년 M월" — 한글 날짜
        3) "YYYY년 N분기" — 분기 표현
        4) "내년 3월", "다음달" 같은 상대 표현
        5) 실패 시 default

    Args:
        today: 상대 표현 해석의 기준점. None이면 실제 오늘 사용.
               (테스트 재현성을 위해 주입 가능)
    """
    t = text.strip()

    # 1) "YYYY-MM" / "YYYY.MM" / "YYYY/MM"
    m = re.search(r"(20\d{2})[-./](0[1-9]|1[0-2])", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}"

    # 2) "YYYY년 M월"
    m = re.search(r"(20\d{2})\s*년\s*(\d{1,2})\s*월", t)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"

    # 3) "YYYY년 N분기/상반기"
    m = re.search(r"(20\d{2})\s*년\s*(1분기|2분기|3분기|4분기|상반기|하반기|Q[1-4])", t, flags=re.IGNORECASE)
    if m:
        year = int(m.group(1))
        q_key = m.group(2).lower()                       # "q1" 소문자화
        month = QUARTER_TO_MONTH.get(q_key) or QUARTER_TO_MONTH.get(m.group(2))
        if month:
            return f"{year}-{month:02d}"

    # 4) "내년 3월", "다음달", 상대 표현
    base = today or date.today()
    for hint, offset in RELATIVE_MONTH_OFFSETS.items():
        if hint in t:
            # "내년 3월" → +12개월 후 3월 (월이 명시되면 그 월 사용)
            m_month = re.search(r"(\d{1,2})\s*월", t)
            if m_month:
                target_month = int(m_month.group(1))
                # "내년"이면 연도만 +1, 월은 주어진 값
                if offset == 12:
                    return f"{base.year + 1}-{target_month:02d}"
                if offset == -12:
                    return f"{base.year - 1}-{target_month:02d}"
            # 월이 명시 안 되면 오프셋 그대로 적용
            total_month = base.month + offset
            year_delta, month = divmod(total_month - 1, 12)
            return f"{base.year + year_delta}-{month + 1:02d}"

    # "2분기"처럼 연도 없이 분기만 들어온 경우 — 기본 연도 + 분기
    m = re.search(r"(1분기|2분기|3분기|4분기|Q[1-4])", t, flags=re.IGNORECASE)
    if m:
        q_key = m.group(1).lower()
        month = QUARTER_TO_MONTH.get(q_key) or QUARTER_TO_MONTH.get(m.group(1))
        if month:
            # 기본 연도는 오늘 연도
            return f"{base.year}-{month:02d}"

    # 5) 최종 폴백
    return default


# ════════════════════════════════════════════════════════════════
# 신뢰수준 매핑
# ════════════════════════════════════════════════════════════════

def detect_alpha(text: str, default: float = 0.95) -> float:
    """신뢰수준(α) 추출. "95%", "95퍼센트", "0.95" 등 지원.

    [주의] '가동률 75%' 같은 다른 맥락의 %를 오인식하지 않도록
    "신뢰/확률/수준/CI" 같은 문맥 단어가 근처에 있을 때만 매칭한다.
    """

    # 1) 문맥 단어 + 퍼센트 — "95% 신뢰", "신뢰수준 95%", "99% 수준" 등
    # 문맥 단어를 앞 또는 뒤 8자 이내에 요구
    ctx_pattern = r"(?:신뢰|확률|수준|CI|구간|보수|공격|안전)"
    m = re.search(
        rf"(?:{ctx_pattern}[^%퍼프]{{0,8}}(\d{{2,3}})\s*(?:%|퍼센트|프로))"
        rf"|(?:(\d{{2,3}})\s*(?:%|퍼센트|프로)[^%\n]{{0,8}}{ctx_pattern})",
        text, flags=re.IGNORECASE,
    )
    if m:
        pct_str = m.group(1) or m.group(2)
        pct = int(pct_str)
        if 50 <= pct <= 99:
            return pct / 100.0

    # 2) "0.95" 같은 분수 표현 (신뢰수준 맥락에서만)
    m = re.search(r"신뢰\s*수준[\s은는이가]*\s*(0?\.\d{2,3})", text)
    if m:
        val = float(m.group(1))
        if 0.5 <= val <= 0.99:
            return val

    # 3) 자연어 힌트
    if "보수적" in text or "안전하게" in text:
        return 0.99                                      # 가장 넓은 구간
    if "공격적" in text or "타이트" in text:
        return 0.90                                      # 좁은 구간

    return default


# ════════════════════════════════════════════════════════════════
# 질의 맥락 탐지 (DAG 조립 시 선택적 삽입용)
# ════════════════════════════════════════════════════════════════

def wants_trend(text: str) -> bool:
    """생산 추세(f_production_trend) 포함 요청인지 판정."""
    # 추세·트렌드 관련 한국어 키워드들
    keywords = ["추세", "트렌드", "최근 흐름", "생산 추세", "동향", "방향"]
    return any(k in text for k in keywords)


def wants_capacity_override(text: str) -> Optional[float]:
    """'가동률 75%로 하면' 같은 요청에서 override 값 추출."""
    m = re.search(r"가동률[\s을를이가]*\s*(\d{2,3})\s*%", text)
    if m:
        pct = int(m.group(1))
        if 0 < pct <= 100:
            return pct / 100.0
    return None
