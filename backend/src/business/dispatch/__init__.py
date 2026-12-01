"""周末机动班派班优化引擎。

子领域相对独立于既有「外请费拨备」链路，仅依赖 numpy / scikit-learn，
纯函数 + 显式状态，便于离线测算与对账。

规则要点见包内各模块文档字符串：
- models   按站重抽历史费用记录（含零元）训练同一组模型；
- engine   整班派给一张单、志愿时长受本站历史范围约束、最大化各模型最低节省额；
- registry 两批并发确认、先确认者得班、输家按余班重算、节省降低需重新确认、对账。
"""

from .data import (
    DispatchScenario,
    MobileShift,
    PendingOrder,
    HistoricalJob,
    StationProfile,
    build_demo_scenario,
)
from .models import StationEnsemble, train_ensembles
from .engine import (
    Assignment,
    BatchPlan,
    evaluate_assignment,
    plan_batch,
    replan_batch,
    station_hour_bounds,
)
from .registry import (
    BatchState,
    ConfirmationResult,
    DispatchRegistry,
    reconciliation,
)

__all__ = [
    "DispatchScenario",
    "MobileShift",
    "PendingOrder",
    "HistoricalJob",
    "StationProfile",
    "build_demo_scenario",
    "StationEnsemble",
    "train_ensembles",
    "Assignment",
    "BatchPlan",
    "evaluate_assignment",
    "plan_batch",
    "replan_batch",
    "station_hour_bounds",
    "BatchState",
    "ConfirmationResult",
    "DispatchRegistry",
    "reconciliation",
]
