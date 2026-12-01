"""派班子领域的数据结构与演示数据生成。

历史修书单（含零元外请费）按站重抽；待处理修书单分两批提交；
机动班为周末若干站共享的可派班次。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from random import Random

# 与既有拨备域保持一致的六个社区志愿修书站。
STATIONS = ("东廊", "北埠", "桥南", "松岭", "西桥", "内湾")


@dataclass(frozen=True)
class HistoricalJob:
    """一张已有费用记录的历史修书单（cost 可为 0 元，零元也是有效样本）。"""

    job_id: str
    station: str
    books: int
    spine_damage: float
    volunteer_hours: float
    cost: float


@dataclass(frozen=True)
class PendingOrder:
    """一张周末待派班的修书单。"""

    order_id: str
    station: str
    books: int
    spine_damage: float
    volunteer_hours: float
    batch_id: str


@dataclass(frozen=True)
class MobileShift:
    """一个周末机动班。整班只能派给同站的一张修书单。"""

    shift_id: str
    station: str
    hours: float
    window: str


@dataclass(frozen=True)
class StationProfile:
    station: str
    history: tuple[HistoricalJob, ...]
    pending: tuple[PendingOrder, ...]
    shifts: tuple[MobileShift, ...]


@dataclass(frozen=True)
class DispatchScenario:
    stations: tuple[str, ...]
    history: tuple[HistoricalJob, ...]
    batches: dict[str, tuple[PendingOrder, ...]]
    shifts: tuple[MobileShift, ...]

    def station(self, name: str) -> StationProfile:
        return StationProfile(
            station=name,
            history=tuple(row for row in self.history if row.station == name),
            pending=tuple(
                row
                for orders in self.batches.values()
                for row in orders
                if row.station == name
            ),
            shifts=tuple(shift for shift in self.shifts if shift.station == name),
        )

    def batch_orders(self, batch_id: str) -> tuple[PendingOrder, ...]:
        return self.batches[batch_id]


# 各站生成参数略有差异，使按站训练的模型各具特征。
_STATION_TUNING = {
    "东廊": (4.55, 0.020, 1.20, -0.050),
    "北埠": (4.70, 0.018, 1.10, -0.045),
    "桥南": (4.62, 0.021, 1.25, -0.052),
    "松岭": (4.48, 0.017, 1.05, -0.043),
    "西桥": (4.72, 0.019, 1.18, -0.048),
    "内湾": (4.60, 0.022, 1.12, -0.046),
}


def _payout(rng: Random, books: int, damage: float, hours: float, station: str) -> float:
    """复合 Poisson–Gamma 风格的外请费生成，天然产出零元与正值并存样本。"""
    intercept, b_books, b_damage, b_hours = _STATION_TUNING[station]
    expected = math.exp(intercept + b_books * books + b_damage * damage + b_hours * hours)
    rate = math.sqrt(expected) / 12.0
    limit = math.exp(-rate)
    event_count, product = 0, rng.random()
    while product > limit:
        event_count += 1
        product *= rng.random()
    if event_count == 0:
        return 0.0
    return round(sum(rng.gammavariate(1.0, expected / rate) for _ in range(event_count)), 2)


def build_demo_scenario(seed: int = 261205) -> DispatchScenario:
    """生成确定性的两批修书单 + 共享机动班演示场景。

    每站约 44 条历史（含零元），两批待处理单在同站竞争机动班，
    从而制造「两批抢同一班」的确认冲突。
    """
    rng = Random(seed)
    history: list[HistoricalJob] = []
    shifts: list[MobileShift] = []
    batches: dict[str, list[PendingOrder]] = {"batch-A": [], "batch-B": []}

    for s_index, station in enumerate(STATIONS):
        # 每站 44 条历史费用记录（含零元）。
        for idx in range(44):
            books = rng.randint(8, 90)
            damage = round(rng.random(), 3)
            hours = rng.randint(9, 54)
            cost = _payout(rng, books, damage, hours, station)
            history.append(
                HistoricalJob(
                    job_id=f"{station}-H{idx + 1:02d}",
                    station=station,
                    books=books,
                    spine_damage=damage,
                    volunteer_hours=float(hours),
                    cost=cost,
                )
            )

        # 每站两个周末机动班（时长不同），两批共享。
        shifts.append(MobileShift(f"{station}-S1", station, 8.0, "周六上午"))
        shifts.append(MobileShift(f"{station}-S2", station, 6.0, "周日下午"))

        # 每站每批 2 张待处理单，特征刻意拉开，便于出现择优与冲突。
        order_features = [
            (78, 0.92, 12),
            (54, 0.74, 16),
            (86, 0.66, 20),
            (30, 0.38, 34),
        ]
        for j, (books, damage, hours) in enumerate(order_features):
            batch_id = "batch-A" if j < 2 else "batch-B"
            tag = "A" if batch_id == "batch-A" else "B"
            order = PendingOrder(
                order_id=f"{station}-{tag}{(j % 2) + 1}",
                station=station,
                books=books,
                spine_damage=damage,
                volunteer_hours=float(hours),
                batch_id=batch_id,
            )
            batches[batch_id].append(order)

    return DispatchScenario(
        stations=STATIONS,
        history=tuple(history),
        batches={key: tuple(value) for key, value in batches.items()},
        shifts=tuple(shifts),
    )
