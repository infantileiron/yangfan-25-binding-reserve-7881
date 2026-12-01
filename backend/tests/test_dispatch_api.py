"""派班 HTTP 接口测试。

用占位环境变量导入 app（不触发 lifespan，因此不连数据库/Redis），
通过依赖覆盖把鉴权替换为测试账号，聚焦路由、校验与业务串联。
"""
from __future__ import annotations

import os

import pytest

# 导入应用前提供占位环境，避免 settings 读取缺失变量。
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/db")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("JWT_SECRET", "test-secret")
os.environ.setdefault("JWT_ISSUER", "test-issuer")

from fastapi.testclient import TestClient  # noqa: E402

from src.main import app  # noqa: E402
from src.routes.dependencies import current_account  # noqa: E402
from tests.factories import make_history  # noqa: E402


class _Account:
    def __init__(self, role):
        self.role = role
        self.email = f"{role}@test.local"


@pytest.fixture
def client():
    app.dependency_overrides[current_account] = lambda: _Account("analyst")
    # 不进入 with 上下文，避免触发 lifespan 中的数据库迁移与 seed。
    yield TestClient(app)
    app.dependency_overrides.clear()


def _scenario_payload():
    history = []
    for station in ("东廊", "北埠"):
        seed = 11 if station == "东廊" else 22
        for row in make_history(station, seed):
            history.append({
                "job_id": row.job_id, "station": row.station, "books": row.books,
                "spine_damage": row.spine_damage, "volunteer_hours": row.volunteer_hours,
                "cost": row.cost,
            })
    shifts = [
        {"shift_id": "东廊-S1", "station": "东廊", "hours": 8.0, "window": "周六上午"},
        {"shift_id": "东廊-S2", "station": "东廊", "hours": 6.0, "window": "周日下午"},
        {"shift_id": "北埠-S1", "station": "北埠", "hours": 8.0, "window": "周六上午"},
    ]
    orders = [
        {"order_id": "东廊-A1", "station": "东廊", "books": 70, "spine_damage": 0.9,
         "volunteer_hours": 12.0, "batch_id": "batch-A"},
        {"order_id": "北埠-A1", "station": "北埠", "books": 60, "spine_damage": 0.8,
         "volunteer_hours": 14.0, "batch_id": "batch-A"},
        {"order_id": "东廊-B1", "station": "东廊", "books": 75, "spine_damage": 0.85,
         "volunteer_hours": 10.0, "batch_id": "batch-B"},
    ]
    return {"history": history, "orders": orders, "shifts": shifts, "seed": 261205}


def test_plan_endpoint_returns_maximin_plan(client):
    payload = _scenario_payload()
    payload["batch_id"] = "batch-A"
    resp = client.post("/api/dispatch/plan", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["batch_id"] == "batch-A"
    plan = body["plan"]
    # 整班不重复、单不重复，且节省非负。
    shift_ids = [a["shift_id"] for a in plan["assignments"]]
    order_ids = [a["order_id"] for a in plan["assignments"]]
    assert len(shift_ids) == len(set(shift_ids))
    assert len(order_ids) == len(set(order_ids))
    assert all(a["min_savings"] >= 0 for a in plan["assignments"])
    # 三模型诊断齐全，且零元样本进入训练。
    for station, diag in body["models"].items():
        assert set(diag["holdout_mae"]) == {"tweedie", "hurdle_gamma", "mlp"}
        assert diag["n_zero"] > 0


def test_plan_unknown_batch_422(client):
    payload = _scenario_payload()
    payload["batch_id"] = "ghost"
    resp = client.post("/api/dispatch/plan", json=payload)
    assert resp.status_code == 422


def test_plan_rejects_invalid_feature(client):
    payload = _scenario_payload()
    payload["batch_id"] = "batch-A"
    payload["history"][0]["cost"] = -5  # 费用不允许负
    resp = client.post("/api/dispatch/plan", json=payload)
    assert resp.status_code == 422


def test_demo_confirm_and_ledger_flow(client):
    client.post("/api/dispatch/demo/reset")
    # A 先确认。
    a = client.post("/api/dispatch/confirm", json={"batch_id": "batch-A"})
    assert a.status_code == 200
    assert a.json()["status"] == "confirmed"
    # B 后确认，可能直接确认或要求重新确认。
    b = client.post("/api/dispatch/confirm", json={"batch_id": "batch-B"})
    assert b.status_code == 200
    if b.json()["status"] == "needs_reconfirmation":
        b2 = client.post(
            "/api/dispatch/confirm",
            json={"batch_id": "batch-B", "accept_replan": True},
        )
        assert b2.json()["status"] == "confirmed"
    ledger = client.get("/api/dispatch/ledger").json()
    assert ledger["reconciled"] is True
    owners = list(ledger["shift_owner"].values())
    assert len(owners) == len(set(ledger["shift_owner"]))


def test_confirm_unknown_batch_404(client):
    client.post("/api/dispatch/demo/reset")
    resp = client.post("/api/dispatch/confirm", json={"batch_id": "nope"})
    assert resp.status_code == 404


def test_requires_authentication():
    # 不覆盖鉴权依赖时，缺失令牌应被拒。
    app.dependency_overrides.clear()
    c = TestClient(app)
    resp = c.get("/api/dispatch/ledger")
    assert resp.status_code == 401
