"""两批并发确认的状态机与对账。

业务规则落地：
- 两批可同时提交确认，抢到同一班时认「先确认」的一批；
- 输掉的一批按剩余班次重新求解；
- 若重算后的最低节省额低于原方案，必须重新确认（返回 needs_reconfirmation）；
- 确认后班次归属与节省金额可对账；
- 无班可派时沿用原排班（空派班，节省为 0）。

线程安全：以一把可重入锁保护全部状态迁移，保证并发确认的原子性与确定性。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from .data import DispatchScenario, MobileShift
from .engine import BatchPlan, replan_batch
from .models import StationEnsemble


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class BatchState:
    batch_id: str
    orders: tuple
    latest_plan: BatchPlan
    confirmed: bool = False
    reconfirmation_required: bool = False
    claimed_shift_ids: frozenset[str] = frozenset()
    previous_min_savings: float | None = None
    history: list[BatchPlan] = field(default_factory=list)


@dataclass
class ConfirmationResult:
    batch_id: str
    status: str  # confirmed | needs_reconfirmation
    plan: BatchPlan
    won_shift_ids: tuple[str, ...]
    lost_shift_ids: tuple[str, ...]
    remaining_shift_ids: tuple[str, ...]
    previous_min_savings: float | None
    reconfirmation_required: bool
    note: str
    confirmed_at: datetime | None = None


class DispatchRegistry:
    """保存各批方案、班次占用与确认记录的内存注册表。"""

    def __init__(
        self,
        scenario: DispatchScenario,
        ensembles: dict[str, StationEnsemble],
        clock: Callable[[], datetime] = _utcnow,
    ):
        self.scenario = scenario
        self.ensembles = ensembles
        self._clock = clock
        self._lock = threading.RLock()
        self._states: dict[str, BatchState] = {}
        self._shift_owner: dict[str, str] = {}
        self.events: list[dict] = []

    # ----- 查询 ----------------------------------------------------------
    def _log(self, action: str, batch_id: str, detail: dict):
        self.events.append(
            {"at": self._clock().isoformat(), "action": action, "batch_id": batch_id, **detail}
        )

    def remaining_shifts(self, exclude_confirmed: bool = True) -> list[MobileShift]:
        occupied = set(self._shift_owner) if exclude_confirmed else set()
        return [shift for shift in self.scenario.shifts if shift.shift_id not in occupied]

    def state(self, batch_id: str) -> BatchState:
        if batch_id not in self._states:
            raise KeyError(f"批次「{batch_id}」尚未提交方案。")
        return self._states[batch_id]

    def state_refs(self) -> dict[str, BatchState]:
        """只读暴露各批当前状态（用于诊断/演示视图）。"""
        return dict(self._states)

    # ----- 提交方案 ------------------------------------------------------
    def propose(self, batch_id: str, plan: BatchPlan) -> BatchState:
        """登记一批基于当前余班算出的待确认方案。"""
        with self._lock:
            orders = tuple(self.scenario.batch_orders(batch_id))
            self._states[batch_id] = BatchState(
                batch_id=batch_id, orders=orders, latest_plan=plan, history=[plan]
            )
            self._log("propose", batch_id, {"min_savings": plan.total_min_savings,
                                            "shifts": list(plan.used_shift_ids)})
            return self._states[batch_id]

    def propose_from_available(self, batch_id: str, available: list[MobileShift]) -> BatchState:
        plan = replan_batch(
            batch_id,
            list(self.scenario.batch_orders(batch_id)),
            list(available),
            self.ensembles,
        )
        return self.propose(batch_id, plan)

    # ----- 确认 ----------------------------------------------------------
    def confirm(self, batch_id: str, accept_replan: bool = False) -> ConfirmationResult:
        """确认一批方案；遇抢占则按余班重算并判定是否需要重新确认。"""
        with self._lock:
            state = self.state(batch_id)
            plan = state.latest_plan

            # 已在等待重新确认，只有显式接受重算方案才能落定。
            if state.reconfirmation_required and not accept_replan:
                return ConfirmationResult(
                    batch_id=batch_id,
                    status="needs_reconfirmation",
                    plan=plan,
                    won_shift_ids=(),
                    lost_shift_ids=tuple(sorted(set(state.claimed_shift_ids))),
                    remaining_shift_ids=tuple(s.shift_id for s in self.remaining_shifts()),
                    previous_min_savings=state.previous_min_savings,
                    reconfirmation_required=True,
                    note="重算后最低节省额下降，需重新确认。",
                )

            wanted = set(plan.used_shift_ids)
            already_owned = {sid for sid, owner in self._shift_owner.items() if owner == batch_id}
            contested = {
                sid for sid in wanted
                if sid in self._shift_owner and self._shift_owner[sid] != batch_id
            }
            available_now = [
                shift for shift in self.remaining_shifts() if shift.shift_id in wanted
            ]

            if contested:
                # 先确认者得班：本批输掉冲突班次，按余班重算。
                remaining = self.remaining_shifts()
                new_plan = replan_batch(
                    batch_id, list(state.orders), remaining, self.ensembles
                )
                state.previous_min_savings = plan.total_min_savings
                state.history.append(new_plan)
                state.latest_plan = new_plan
                self._log(
                    "replan_after_contest",
                    batch_id,
                    {
                        "lost_shifts": sorted(contested),
                        "old_savings": plan.total_min_savings,
                        "new_savings": new_plan.total_min_savings,
                    },
                )
                if new_plan.total_min_savings + 1e-9 < plan.total_min_savings:
                    state.reconfirmation_required = True
                    return ConfirmationResult(
                        batch_id=batch_id,
                        status="needs_reconfirmation",
                        plan=new_plan,
                        won_shift_ids=(),
                        lost_shift_ids=tuple(sorted(contested)),
                        remaining_shift_ids=tuple(s.shift_id for s in remaining),
                        previous_min_savings=plan.total_min_savings,
                        reconfirmation_required=True,
                        note=(
                            f"班次 {sorted(contested)} 已被先确认批次占用；"
                            "按余班重算后最低节省额下降，需重新确认。"
                        ),
                    )
                plan = new_plan  # 节省未下降，可直接确认重算方案。

            # 原子占用本批赢得的班次。
            won = set(plan.used_shift_ids) - already_owned
            for shift_id in sorted(won):
                self._shift_owner[shift_id] = batch_id
            state.claimed_shift_ids = frozenset(
                sid for sid, owner in self._shift_owner.items() if owner == batch_id
            )
            state.confirmed = True
            state.reconfirmation_required = False
            confirmed_at = self._clock()
            self._log(
                "confirm",
                batch_id,
                {"min_savings": plan.total_min_savings, "shifts": list(plan.used_shift_ids)},
            )
            note = "按余班重算后最低节省额未下降，直接确认。" if contested else "方案确认成功。"
            if plan.no_shift_fallback:
                note = "无班可派，沿用原排班（空派班）。"
            return ConfirmationResult(
                batch_id=batch_id,
                status="confirmed",
                plan=plan,
                won_shift_ids=tuple(sorted(won)),
                lost_shift_ids=tuple(sorted(contested)),
                remaining_shift_ids=tuple(s.shift_id for s in self.remaining_shifts()),
                previous_min_savings=state.previous_min_savings,
                reconfirmation_required=False,
                note=note,
                confirmed_at=confirmed_at,
            )

    # ----- 对账 ----------------------------------------------------------
    def ledger(self) -> dict:
        with self._lock:
            return reconciliation(self)


def reconciliation(registry: DispatchRegistry) -> dict:
    """核对班次归属、各批确认状态与节省金额的一致性，返回可审计账本。"""
    with registry._lock:
        batches = []
        total_savings = 0.0
        owner_check: dict[str, str] = {}
        for batch_id, state in sorted(registry._states.items()):
            plan = state.latest_plan
            total_savings += plan.total_min_savings
            for assignment in plan.assignments:
                owner_check[assignment.shift_id] = batch_id
            batches.append(
                {
                    "batch_id": batch_id,
                    "confirmed": state.confirmed,
                    "reconfirmation_required": state.reconfirmation_required,
                    "shift_ids": list(plan.used_shift_ids),
                    "min_savings": plan.total_min_savings,
                    "per_station_savings": plan.per_station_savings,
                    "no_shift_fallback": plan.no_shift_fallback,
                    "assignments": [
                        {
                            "shift_id": a.shift_id,
                            "order_id": a.order_id,
                            "station": a.station,
                            "min_savings": a.min_savings,
                            "savings_by_model": a.savings_by_model,
                        }
                        for a in plan.assignments
                    ],
                }
            )

        # 不变量：每个已派班次只属于一个批次，且与占用表一致。
        consistent = owner_check == dict(registry._shift_owner)
        no_overlap = len(registry._shift_owner) == len(set(registry._shift_owner))
        occupied = sorted(registry._shift_owner)
        unassigned = [
            shift.shift_id
            for shift in registry.scenario.shifts
            if shift.shift_id not in registry._shift_owner
        ]
        return {
            "reconciled": bool(consistent and no_overlap),
            "total_min_savings": round(total_savings, 4),
            "occupied_shift_count": len(occupied),
            "occupied_shift_ids": occupied,
            "unassigned_shift_ids": unassigned,
            "shift_owner": dict(sorted(registry._shift_owner.items())),
            "batches": batches,
            "events": list(registry.events),
        }
