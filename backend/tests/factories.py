"""确定性的小型派班场景与可控假模型，供各规则测试复用。"""
from __future__ import annotations

import math
from random import Random

from src.business.dispatch.data import (
    DispatchScenario,
    HistoricalJob,
    MobileShift,
    PendingOrder,
)
from src.business.dispatch.models import StationEnsemble


def make_history(station: str, seed: int, n: int = 32) -> list[HistoricalJob]:
    """生成含零元与正值的历史费用记录，志愿时长落在固定范围内。"""
    rng = Random(seed)
    rows = []
    for idx in range(n):
        books = rng.randint(10, 80)
        damage = round(rng.uniform(0.05, 0.95), 3)
        hours = float(rng.randint(10, 50))
        # 约三分之一零元，其余为正费用。
        cost = 0.0 if idx % 3 == 0 else round(80 + 400 * rng.random(), 2)
        rows.append(
            HistoricalJob(
                job_id=f"{station}-H{idx:02d}",
                station=station,
                books=books,
                spine_damage=damage,
                volunteer_hours=hours,
                cost=cost,
            )
        )
    return rows


def small_scenario() -> DispatchScenario:
    stations = ("东廊", "北埠")
    history = tuple(make_history("东廊", 11) + make_history("北埠", 22))
    shifts = (
        MobileShift("东廊-S1", "东廊", 8.0, "周六上午"),
        MobileShift("东廊-S2", "东廊", 6.0, "周日下午"),
        MobileShift("北埠-S1", "北埠", 8.0, "周六上午"),
    )
    batch_a = (
        PendingOrder("东廊-A1", "东廊", 70, 0.9, 12.0, "batch-A"),
        PendingOrder("东廊-A2", "东廊", 40, 0.5, 30.0, "batch-A"),
        PendingOrder("北埠-A1", "北埠", 60, 0.8, 14.0, "batch-A"),
    )
    batch_b = (
        PendingOrder("东廊-B1", "东廊", 75, 0.85, 10.0, "batch-B"),
        PendingOrder("北埠-B1", "北埠", 55, 0.7, 16.0, "batch-B"),
    )
    return DispatchScenario(
        stations=stations,
        history=history,
        batches={"batch-A": batch_a, "batch-B": batch_b},
        shifts=shifts,
    )


class FakeEnsemble(StationEnsemble):
    """可控模型：费用随志愿时长线性下降，节省可精确预测。

    forecast = base - rate * volunteer_hours（截断到 0），
    三个模型给定不同 base/rate，用于检验 maximin 取最小值。
    """

    def __init__(self, station, hour_min=10.0, hour_max=50.0, specs=None):
        if specs is None:
            # 每模型 (base, rate)；派班增加时长 -> 费用下降 -> 正节省。
            specs = {
                "tweedie": (500.0, 6.0),
                "hurdle_gamma": (400.0, 4.0),
                "mlp": (600.0, 8.0),
            }
        super().__init__(
            station=station,
            models={},
            hour_min=hour_min,
            hour_max=hour_max,
            metrics={k: {"holdout_mae": 0.0} for k in specs},
            n_history=32,
            n_zero=11,
            n_positive=21,
            holdout_size=8,
        )
        self.specs = specs

    def predict(self, row) -> dict[str, float]:
        hours = float(row["volunteer_hours"])
        return {
            name: max(0.0, base - rate * hours)
            for name, (base, rate) in self.specs.items()
        }


def fake_ensembles() -> dict[str, FakeEnsemble]:
    return {"东廊": FakeEnsemble("东廊"), "北埠": FakeEnsemble("北埠")}
