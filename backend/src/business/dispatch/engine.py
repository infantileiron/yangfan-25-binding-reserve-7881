"""派班优化引擎。

约束与目标（来自业务规则）：
- 一个机动班整班派给同站的一张修书单，不能拆分、不能跨站；
- 派班后该单的志愿时长 = 原志愿时长 + 班次时长，并截断到本站历史志愿时长范围；
- 用同一组模型分别估「派班前 / 派班后」外请费，节省 = 派班前 − 派班后（不为负）；
- 各站一起分班，目标是让「各模型估出的最低节省额」尽量高（maximin，保守口径）；
- 无班可派或没有正节省的派法时，沿用原排班（空派班）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import MobileShift, PendingOrder
from .models import StationEnsemble


def station_hour_bounds(ensemble: StationEnsemble) -> tuple[float, float]:
    """本站历史志愿时长范围，派班后的有效志愿时长不得越界。"""
    return ensemble.hour_min, ensemble.hour_max


def _effective_hours(order: PendingOrder, shift: MobileShift, ensemble: StationEnsemble) -> float:
    low, high = station_hour_bounds(ensemble)
    return min(max(order.volunteer_hours + shift.hours, low), high)


def _forecast(ensemble: StationEnsemble, row: dict) -> dict[str, float]:
    return ensemble.predict(row)


@dataclass(frozen=True)
class Assignment:
    """一张机动班整班派给一张修书单的决定及其节省测算。"""

    shift_id: str
    order_id: str
    station: str
    shift_hours: float
    original_hours: float
    effective_hours: float
    hours_capped: bool
    forecast_before: dict[str, float]
    forecast_after: dict[str, float]
    savings_by_model: dict[str, float]
    min_savings: float

    def total_savings(self) -> float:
        return self.min_savings


@dataclass(frozen=True)
class BatchPlan:
    """一个批次在给定可用班次下的最优分班方案。"""

    batch_id: str
    assignments: tuple[Assignment, ...]
    total_min_savings: float
    considered_shifts: tuple[str, ...]
    used_shift_ids: tuple[str, ...]
    per_station_savings: dict[str, float]
    no_shift_fallback: bool
    ranking: list = field(default_factory=list)


def evaluate_assignment(
    order: PendingOrder, shift: MobileShift, ensemble: StationEnsemble
) -> Assignment:
    """用同一组模型估一张单派一个班前后的外请费与各模型节省额。"""
    if order.station != shift.station:
        raise ValueError("机动班只能派给同站修书单。")
    effective = _effective_hours(order, shift, ensemble)
    before_row = {
        "books": order.books,
        "spine_damage": order.spine_damage,
        "volunteer_hours": order.volunteer_hours,
    }
    after_row = {**before_row, "volunteer_hours": effective}
    before = {k: round(v, 4) for k, v in _forecast(ensemble, before_row).items()}
    after = {k: round(v, 4) for k, v in _forecast(ensemble, after_row).items()}
    savings = {
        name: round(max(0.0, before[name] - after[name]), 4) for name in before
    }
    return Assignment(
        shift_id=shift.shift_id,
        order_id=order.order_id,
        station=order.station,
        shift_hours=shift.hours,
        original_hours=order.volunteer_hours,
        effective_hours=effective,
        hours_capped=abs(effective - (order.volunteer_hours + shift.hours)) > 1e-9,
        forecast_before=before,
        forecast_after=after,
        savings_by_model=savings,
        min_savings=round(min(savings.values()), 4),
    )


def _station_options(
    orders: list[PendingOrder],
    shifts: list[MobileShift],
    ensemble: StationEnsemble,
) -> list[Assignment]:
    """枚举本站所有合法的（班次 → 单）整班派法，仅保留正的最低节省额。"""
    options: list[Assignment] = []
    for shift in shifts:
        for order in orders:
            candidate = evaluate_assignment(order, shift, ensemble)
            if candidate.min_savings > 0:
                options.append(candidate)
    return options


def _best_station_matching(
    options: list[Assignment],
) -> tuple[dict[str, Assignment], float]:
    """本站内做班次/单不重叠的最优匹配，最大化最低节省额之和。

    规模小（每站班次数与单数均为个位），用按班次的 DFS 穷举，
    配合班次、单、节省的稳定键保证结果可复现、可对账。
    """
    by_shift: dict[str, list[Assignment]] = {}
    for option in options:
        by_shift.setdefault(option.shift_id, []).append(option)
    shift_ids = sorted(by_shift)

    best: dict[str, Assignment] = {}
    best_score = -1.0

    def dfs(index: int, used_orders: set, chosen: dict[str, Assignment], score: float):
        nonlocal best, best_score
        if index == len(shift_ids):
            if score > best_score + 1e-9 or (
                abs(score - best_score) <= 1e-9 and _signature(chosen) < _signature(best)
            ):
                best, best_score = dict(chosen), score
            return
        shift_id = shift_ids[index]
        # 该班不派（沿用原排班）也是一条分支。
        dfs(index + 1, used_orders, chosen, score)
        for candidate in sorted(
            by_shift[shift_id],
            key=lambda a: (-a.min_savings, a.order_id),
        ):
            if candidate.order_id in used_orders:
                continue
            chosen[shift_id] = candidate
            dfs(index + 1, used_orders | {candidate.order_id}, chosen, score + candidate.min_savings)
            chosen.pop(shift_id, None)

    dfs(0, set(), {}, 0.0)
    return best, max(best_score, 0.0)


def _signature(chosen: dict[str, Assignment]) -> tuple:
    return tuple((shift_id, chosen[shift_id].order_id) for shift_id in sorted(chosen))


def plan_batch(
    batch_id: str,
    orders: list[PendingOrder],
    available_shifts: list[MobileShift],
    ensembles: dict[str, StationEnsemble],
) -> BatchPlan:
    """各站一起分班，对该批次求 maximin 节省最高的方案。"""
    considered = sorted(shift.shift_id for shift in available_shifts)
    assignments: list[Assignment] = []
    per_station: dict[str, float] = {}
    ranking: list[dict] = []

    for station in sorted({order.station for order in orders}):
        ensemble = ensembles[station]
        station_orders = [order for order in orders if order.station == station]
        station_shifts = [shift for shift in available_shifts if shift.station == station]
        options = _station_options(station_orders, station_shifts, ensemble)
        for option in sorted(
            options, key=lambda a: (-a.min_savings, a.shift_id, a.order_id)
        ):
            ranking.append(
                {
                    "station": station,
                    "shift_id": option.shift_id,
                    "order_id": option.order_id,
                    "min_savings": option.min_savings,
                }
            )
        chosen, score = _best_station_matching(options)
        per_station[station] = round(score, 4)
        assignments.extend(chosen.values())

    assignments.sort(key=lambda a: (a.station, a.shift_id, a.order_id))
    total = round(sum(a.min_savings for a in assignments), 4)
    used = sorted(a.shift_id for a in assignments)
    return BatchPlan(
        batch_id=batch_id,
        assignments=tuple(assignments),
        total_min_savings=total,
        considered_shifts=tuple(considered),
        used_shift_ids=tuple(used),
        per_station_savings=per_station,
        no_shift_fallback=len(assignments) == 0,
        ranking=ranking,
    )


def replan_batch(
    batch_id: str,
    orders: list[PendingOrder],
    remaining_shifts: list[MobileShift],
    ensembles: dict[str, StationEnsemble],
) -> BatchPlan:
    """按余班重算（与 plan_batch 同一求解器，仅可用班次集合不同）。"""
    return plan_batch(batch_id, orders, remaining_shifts, ensembles)
