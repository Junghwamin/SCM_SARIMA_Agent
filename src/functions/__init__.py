"""src/functions — Layer 2 함수 라이브러리.

외부에서 `from src.functions import f_demand` 같은 형태로 사용 가능하도록 re-export.
"""

# 각 함수를 패키지 레벨에서 노출 — Executor가 이름으로 찾기 쉽게 함
from src.functions.f_demand import f_demand                              # noqa: F401
from src.functions.f_production_trend import f_production_trend          # noqa: F401
from src.functions.f_capacity import f_capacity                          # noqa: F401
from src.functions.f_min_production import f_min_production              # noqa: F401
from src.functions.f_report import f_report                              # noqa: F401

# FUNCTION_REGISTRY — Executor가 function name(str)로 실제 callable을 찾는 매핑
# 이 dict가 Layer 3와 Layer 2의 유일한 연결 지점 — 중앙 집중화로 함수 추가/제거 용이
FUNCTION_REGISTRY = {
    "f_demand": f_demand,
    "f_production_trend": f_production_trend,
    "f_capacity": f_capacity,
    "f_min_production": f_min_production,
    "f_report": f_report,
}
