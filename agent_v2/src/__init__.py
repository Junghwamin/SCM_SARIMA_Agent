"""agent_v2 — 범용 대화형 Agent (code_v2와 완전 격리).

[격리 규칙 — Q1=C 결정 반영]
    - code_v2 모듈을 import하지 않는다
    - code_v2/scripts/ 을 실행하지 않는다
    - 오직 logs/, paper_v2/, references/ 등 '문서·로그'만 읽는다
"""
