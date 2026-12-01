"""派班应用服务：入参 -> 领域对象 -> 引擎 -> 可序列化视图。"""
from __future__ import annotations

import threading

from src.business.dispatch.data import (
    DispatchScenario,
    HistoricalJob,
    MobileShift,
    PendingOrder,
    build_demo_scenario,
)
from src.business.dispatch.engine import plan_batch
from src.business.dispatch.models import train_ensembles
from src.business.dispatch.registry import DispatchRegistry
from src.schemas.dispatch import ScenarioIn


def build_scenario(payload: ScenarioIn) -> DispatchScenario:
    history = tuple(
        HistoricalJob(
            job_id=row.job_id, station=row.station, books=row.books,
            spine_damage=row.spine_damage, volunteer_hours=row.volunteer_hours,
            cost=row.cost,
        )
        for row in payload.history
    )
    shifts = tuple(
        MobileShift(shift_id=s.shift_id, station=s.station, hours=s.hours, window=s.window)
        for s in payload.shifts
    )
    batches: dict[str, list[PendingOrder]] = {}
    for order in payload.orders:
        batches.setdefault(order.batch_id, []).append(
            PendingOrder(
                order_id=order.order_id, station=order.station, books=order.books,
                spine_damage=order.spine_damage, volunteer_hours=order.volunteer_hours,
                batch_id=order.batch_id,
            )
        )
    stations = tuple(dict.fromkeys(row.station for row in history))
    return DispatchScenario(
        stations=stations,
        history=history,
        batches={key: tuple(value) for key, value in batches.items()},
        shifts=shifts,
    )


def assignment_view(assignment) -> dict:
    return {
        "shift_id": assignment.shift_id,
        "order_id": assignment.order_id,
        "station": assignment.station,
        "shift_hours": assignment.shift_hours,
        "original_hours": assignment.original_hours,
        "effective_hours": assignment.effective_hours,
        "hours_capped": assignment.hours_capped,
        "forecast_before": assignment.forecast_before,
        "forecast_after": assignment.forecast_after,
        "savings_by_model": assignment.savings_by_model,
        "min_savings": assignment.min_savings,
    }


def plan_view(plan) -> dict:
    return {
        "batch_id": plan.batch_id,
        "total_min_savings": plan.total_min_savings,
        "used_shift_ids": list(plan.used_shift_ids),
        "considered_shift_ids": list(plan.considered_shifts),
        "per_station_savings": plan.per_station_savings,
        "no_shift_fallback": plan.no_shift_fallback,
        "assignments": [assignment_view(a) for a in plan.assignments],
    }


def model_diagnostics(ensembles) -> dict:
    return {
        station: {
            "n_history": e.n_history,
            "n_zero": e.n_zero,
            "n_positive": e.n_positive,
            "hour_range": [e.hour_min, e.hour_max],
            "holdout_mae": {name: round(m["holdout_mae"], 4) for name, m in e.metrics.items()},
        }
        for station, e in ensembles.items()
    }


def solve(payload: ScenarioIn, batch_id: str) -> dict:
    scenario = build_scenario(payload)
    if batch_id not in scenario.batches:
        raise KeyError(batch_id)
    ensembles = train_ensembles(scenario, seed=payload.seed)
    plan = plan_batch(
        batch_id, list(scenario.batch_orders(batch_id)), list(scenario.shifts), ensembles
    )
    return {
        "batch_id": batch_id,
        "models": model_diagnostics(ensembles),
        "plan": plan_view(plan),
    }


# --- 进程内演示注册表：模拟两批并发确认（带锁，单实例足够演示与对账） ---------
class DemoSession:
    def __init__(self):
        self._lock = threading.RLock()
        self._registry: DispatchRegistry | None = None

    def _ensure(self) -> DispatchRegistry:
        with self._lock:
            if self._registry is None:
                scenario = build_demo_scenario()
                ensembles = train_ensembles(scenario)
                self._registry = DispatchRegistry(scenario, ensembles)
                all_shifts = list(scenario.shifts)
                for batch in scenario.batches:
                    plan = plan_batch(
                        batch, list(scenario.batch_orders(batch)), all_shifts, ensembles
                    )
                    self._registry.propose(batch, plan)
            return self._registry

    def reset(self) -> DispatchRegistry:
        with self._lock:
            self._registry = None
            return self._ensure()

    def confirm(self, batch_id: str, accept_replan: bool) -> dict:
        registry = self._ensure()
        result = registry.confirm(batch_id, accept_replan=accept_replan)
        return {
            "batch_id": result.batch_id,
            "status": result.status,
            "reconfirmation_required": result.reconfirmation_required,
            "won_shift_ids": list(result.won_shift_ids),
            "lost_shift_ids": list(result.lost_shift_ids),
            "remaining_shift_ids": list(result.remaining_shift_ids),
            "previous_min_savings": result.previous_min_savings,
            "note": result.note,
            "plan": plan_view(result.plan),
        }

    def ledger(self) -> dict:
        return self._ensure().ledger()


DEMO_SESSION = DemoSession()
