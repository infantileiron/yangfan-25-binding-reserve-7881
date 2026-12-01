"""周末机动班派班 HTTP 接口。

- POST /api/dispatch/plan     无状态：按场景为指定批次求 maximin 最优分班；
- GET  /api/dispatch/demo     查看演示场景与各批待确认方案；
- POST /api/dispatch/confirm  两批并发确认（先确认者得班，输家按余班重算）；
- GET  /api/dispatch/ledger   确认后班次归属与节省金额对账。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.routes.dependencies import analyst, current_account
from src.schemas.dispatch import BatchConfirmation, PlanRequest
from src.services import dispatch as dispatch_service

router = APIRouter(prefix="/dispatch", dependencies=[Depends(current_account)])


@router.post("/plan", summary="按场景为一批修书单规划机动班（maximin 节省最高）")
def plan(payload: PlanRequest):
    try:
        return dispatch_service.solve(payload, payload.batch_id)
    except KeyError:
        raise HTTPException(422, f"场景中不存在批次「{payload.batch_id}」。")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/demo", summary="查看演示派班注册表的当前方案")
def demo():
    registry = dispatch_service.DEMO_SESSION._ensure()
    return {
        "ledger": registry.ledger(),
        "batches": {
            batch_id: dispatch_service.plan_view(state.latest_plan)
            for batch_id, state in registry.state_refs().items()
        },
    }


@router.post("/confirm", summary="确认一批方案（并发抢班按先确认者得班处理）",
             dependencies=[Depends(analyst)])
def confirm(body: BatchConfirmation):
    try:
        return dispatch_service.DEMO_SESSION.confirm(body.batch_id, body.accept_replan)
    except KeyError:
        raise HTTPException(404, f"批次「{body.batch_id}」尚未提交方案。")


@router.post("/demo/reset", summary="重置演示派班注册表", dependencies=[Depends(analyst)])
def reset_demo():
    registry = dispatch_service.DEMO_SESSION.reset()
    return {"reset": True, "ledger": registry.ledger()}


@router.get("/ledger", summary="班次归属与节省金额对账")
def ledger():
    return dispatch_service.DEMO_SESSION.ledger()
