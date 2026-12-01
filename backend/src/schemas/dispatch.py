"""周末机动班派班的请求模型。

采用请求驱动的无状态设计：客户端提交场景与批次，服务端返回规划；
并发确认所需的注册表状态由客户端在各请求间携带（或使用进程内演示注册表）。
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
StationName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class DispatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HistoryIn(DispatchRequest):
    job_id: Identifier
    station: StationName
    books: Annotated[int, Field(ge=1, le=150)]
    spine_damage: Annotated[float, Field(ge=0, le=1)]
    volunteer_hours: Annotated[float, Field(ge=0, le=60)]
    cost: Annotated[float, Field(ge=0, le=10000)]  # 含零元，零元也是有效样本


class OrderIn(DispatchRequest):
    order_id: Identifier
    station: StationName
    books: Annotated[int, Field(ge=1, le=150)]
    spine_damage: Annotated[float, Field(ge=0, le=1)]
    volunteer_hours: Annotated[float, Field(ge=0, le=60)]
    batch_id: Identifier


class ShiftIn(DispatchRequest):
    shift_id: Identifier
    station: StationName
    hours: Annotated[float, Field(gt=0, le=24)]
    window: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)] = "周末"


class ScenarioIn(DispatchRequest):
    history: Annotated[list[HistoryIn], Field(min_length=1, max_length=5000)]
    orders: Annotated[list[OrderIn], Field(min_length=1, max_length=1000)]
    shifts: Annotated[list[ShiftIn], Field(min_length=1, max_length=500)]
    seed: Annotated[int, Field(ge=0, le=10_000_000)] = 261205


class PlanRequest(ScenarioIn):
    batch_id: Identifier


class BatchConfirmation(DispatchRequest):
    batch_id: Identifier
    accept_replan: bool = False
