"""端到端演示：两批周末修书单共享机动班的派班、抢班与对账。

运行（在 backend/ 目录）：
    python -m src.business.dispatch.demo
"""
from __future__ import annotations

import json

from .data import build_demo_scenario
from .engine import plan_batch
from .models import train_ensembles
from .registry import DispatchRegistry


def run_demo() -> dict:
    scenario = build_demo_scenario()
    ensembles = train_ensembles(scenario)

    registry = DispatchRegistry(scenario, ensembles)

    # 两批都基于「全部机动班尚可用」同时提交方案（必然存在同站抢班）。
    all_shifts = list(scenario.shifts)
    plan_a = plan_batch("batch-A", list(scenario.batch_orders("batch-A")), all_shifts, ensembles)
    plan_b = plan_batch("batch-B", list(scenario.batch_orders("batch-B")), all_shifts, ensembles)
    registry.propose("batch-A", plan_a)
    registry.propose("batch-B", plan_b)

    # A 先确认，赢走它方案中的班次。
    confirm_a_first = registry.confirm("batch-A")
    # B 后确认，若抢到同一班则按余班重算；节省下降则需重新确认。
    confirm_b = registry.confirm("batch-B")
    confirm_b_final = None
    if confirm_b.status == "needs_reconfirmation":
        confirm_b_final = registry.confirm("batch-B", accept_replan=True)

    ledger = registry.ledger()
    return {
        "station_model_diagnostics": {
            station: {
                "n_history": ensemble.n_history,
                "n_zero": ensemble.n_zero,
                "n_positive": ensemble.n_positive,
                "hour_range": [ensemble.hour_min, ensemble.hour_max],
                "holdout_mae": {
                    name: round(metric["holdout_mae"], 4)
                    for name, metric in ensemble.metrics.items()
                },
            }
            for station, ensemble in ensembles.items()
        },
        "batch_A_first_confirmation": _serialize_confirmation(confirm_a_first),
        "batch_B_confirmation": _serialize_confirmation(confirm_b),
        "batch_B_reconfirmation": (
            _serialize_confirmation(confirm_b_final) if confirm_b_final else None
        ),
        "ledger": ledger,
    }


def _serialize_confirmation(result) -> dict:
    return {
        "batch_id": result.batch_id,
        "status": result.status,
        "won_shift_ids": list(result.won_shift_ids),
        "lost_shift_ids": list(result.lost_shift_ids),
        "remaining_shift_ids": list(result.remaining_shift_ids),
        "previous_min_savings": result.previous_min_savings,
        "reconfirmation_required": result.reconfirmation_required,
        "note": result.note,
        "plan_min_savings": result.plan.total_min_savings,
        "assignments": [
            {
                "shift_id": a.shift_id,
                "order_id": a.order_id,
                "station": a.station,
                "shift_hours": a.shift_hours,
                "original_hours": a.original_hours,
                "effective_hours": a.effective_hours,
                "hours_capped": a.hours_capped,
                "forecast_before": a.forecast_before,
                "forecast_after": a.forecast_after,
                "savings_by_model": a.savings_by_model,
                "min_savings": a.min_savings,
            }
            for a in result.plan.assignments
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
