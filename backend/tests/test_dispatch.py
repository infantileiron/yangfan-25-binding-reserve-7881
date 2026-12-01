"""派班子领域的规则测试。

覆盖：
1. 按站重抽含零元历史，训练同一组三模型；
2. 整班派给一张单、不可拆分/跨站；
3. 派班后志愿时长限于本站历史范围（截断）；
4. 同一组模型估派班前后费用，maximin 取各模型最低节省额；
5. 各站一起分班、最大化最低节省额、单/班不重叠；
6. 两批并发抢班，先确认者得班，输家按余班重算；
7. 重算节省下降必须重新确认，显式接受后才落定；
8. 无班可派沿用原排班（空派班，节省 0）；
9. 确认后账本可对账，班次归属唯一不重叠；
10. 真实模型端到端可复现。
"""
from __future__ import annotations

import threading

import pytest

from src.business.dispatch.data import (
    DispatchScenario,
    HistoricalJob,
    MobileShift,
    PendingOrder,
    build_demo_scenario,
)
from src.business.dispatch.engine import (
    evaluate_assignment,
    plan_batch,
    replan_batch,
    station_hour_bounds,
)
from src.business.dispatch.models import (
    MIN_HISTORY,
    HurdleGamma,
    model_factories,
    train_ensembles,
)
from src.business.dispatch.registry import DispatchRegistry

from .factories import FakeEnsemble, fake_ensembles, small_scenario


# --- 1. 按站训练、零元参与、同一组模型 ------------------------------------
def test_train_ensembles_keep_zero_cost_and_share_model_set():
    scenario = small_scenario()
    ensembles = train_ensembles(scenario)
    assert set(ensembles) == {"东廊", "北埠"}
    for station, ensemble in ensembles.items():
        assert ensemble.n_zero >= 4 and ensemble.n_positive >= 4
        # 同一组模型：三站结构一致的模型集合。
        assert set(ensemble.models) == set(model_factories().keys())
        # 志愿时长范围来自本站历史。
        history_hours = [h.volunteer_hours for h in scenario.station(station).history]
        assert ensemble.hour_min == min(history_hours)
        assert ensemble.hour_max == max(history_hours)
        for metric in ensemble.metrics.values():
            assert metric["holdout_mae"] >= 0


def test_insufficient_history_raises():
    scenario = small_scenario()
    # 截断东廊历史到低于门槛。
    short = HistoricalJob(
        job_id="x", station="东廊", books=10, spine_damage=0.5,
        volunteer_hours=12.0, cost=0.0,
    )
    scenario = DispatchScenario(
        stations=scenario.stations,
        history=tuple([short] * (MIN_HISTORY - 1))
        + tuple(h for h in scenario.history if h.station == "北埠"),
        batches=scenario.batches,
        shifts=scenario.shifts,
    )
    with pytest.raises(ValueError, match="历史修书单不足"):
        train_ensembles(scenario)


def test_missing_station_history_raises():
    scenario = small_scenario()
    # 出现一个没有任何历史记录的新站点。
    orphan_order = PendingOrder("南站-X", "南站", 60, 0.8, 14.0, "batch-A")
    scenario = DispatchScenario(
        stations=scenario.stations,
        history=scenario.history,
        batches={**scenario.batches, "batch-A": scenario.batches["batch-A"] + (orphan_order,)},
        shifts=scenario.shifts,
    )
    with pytest.raises(ValueError, match="缺少历史费用记录"):
        train_ensembles(scenario)


def test_hurdle_gamma_handles_all_zero_and_mixed():
    import numpy as np

    X = np.arange(20, dtype=float).reshape(-1, 1)
    y_mixed = np.array([0.0, 0.0, 100.0, 150.0] * 5)
    model = HurdleGamma().fit(X, y_mixed)
    preds = model.predict(X)
    assert (preds >= 0).all()
    all_zero = HurdleGamma().fit(X, np.zeros(20))
    assert (all_zero.predict(X) == 0).all()


# --- 2 & 3. 整班派单、跨站拒绝、时长截断 -----------------------------------
def test_assignment_rejects_cross_station():
    ensemble = fake_ensembles()["东廊"]
    order = PendingOrder("北埠-X", "北埠", 60, 0.8, 14.0, "batch-A")
    shift = MobileShift("东廊-S1", "东廊", 8.0, "周六上午")
    with pytest.raises(ValueError, match="同站"):
        evaluate_assignment(order, shift, ensemble)


def test_volunteer_hours_clamped_to_station_range():
    ensemble = FakeEnsemble("东廊", hour_min=10.0, hour_max=20.0)
    # 原 16h + 8h = 24h，超出本站上限 20h，应截断并标记 capped。
    order = PendingOrder("东廊-A1", "东廊", 70, 0.9, 16.0, "batch-A")
    shift = MobileShift("东廊-S1", "东廊", 8.0, "周六上午")
    assignment = evaluate_assignment(order, shift, ensemble)
    low, high = station_hour_bounds(ensemble)
    assert assignment.effective_hours == high == 20.0
    assert assignment.hours_capped is True

    # 未越界则不截断。
    shift_short = MobileShift("东廊-S2", "东廊", 2.0, "周日下午")
    inside = evaluate_assignment(order, shift_short, ensemble)
    assert inside.effective_hours == 18.0
    assert inside.hours_capped is False
    assert low == 10.0


# --- 4. 同一组模型前后费用与 maximin 节省 ----------------------------------
def test_savings_are_before_minus_after_and_maximin():
    ensemble = FakeEnsemble("东廊")
    order = PendingOrder("东廊-A1", "东廊", 70, 0.9, 12.0, "batch-A")
    shift = MobileShift("东廊-S1", "东廊", 8.0, "周六上午")
    a = evaluate_assignment(order, shift, ensemble)
    # forecast = base - rate * hours
    expected_before = {"tweedie": 500 - 6 * 12, "hurdle_gamma": 400 - 4 * 12,
                       "mlp": 600 - 8 * 12}
    expected_after = {"tweedie": 500 - 6 * 20, "hurdle_gamma": 400 - 4 * 20,
                      "mlp": 600 - 8 * 20}
    for name in expected_before:
        assert a.forecast_before[name] == pytest.approx(expected_before[name])
        assert a.forecast_after[name] == pytest.approx(expected_after[name])
        assert a.savings_by_model[name] == pytest.approx(
            expected_before[name] - expected_after[name]
        )
    # 最低节省额 = 三个模型节省额的最小值（hurdle 4*8=32 最小）。
    assert a.min_savings == pytest.approx(min(a.savings_by_model.values()))
    assert a.min_savings == pytest.approx(32.0)


def test_savings_never_negative():
    # rate 为负：增加时长反而提高费用，节省被截断为 0，且不进入候选。
    ensemble = FakeEnsemble("东廊", specs={
        "tweedie": (500.0, -6.0), "hurdle_gamma": (400.0, -4.0),
        "mlp": (600.0, -8.0)})
    order = PendingOrder("东廊-A1", "东廊", 70, 0.9, 12.0, "batch-A")
    shift = MobileShift("东廊-S1", "东廊", 8.0, "周六上午")
    a = evaluate_assignment(order, shift, ensemble)
    assert all(value == 0 for value in a.savings_by_model.values())
    assert a.min_savings == 0


# --- 5. 各站一起分班、最大化最低节省、不重叠 --------------------------------
def test_plan_assigns_whole_shift_once_and_orders_unique():
    scenario = small_scenario()
    ensembles = fake_ensembles()
    orders = list(scenario.batch_orders("batch-A"))
    plan = plan_batch("batch-A", orders, list(scenario.shifts), ensembles)
    shift_ids = [a.shift_id for a in plan.assignments]
    order_ids = [a.order_id for a in plan.assignments]
    assert len(shift_ids) == len(set(shift_ids))
    assert len(order_ids) == len(set(order_ids))
    # 每个派班都是整班派给同站一张单。
    for a in plan.assignments:
        shift = next(s for s in scenario.shifts if s.shift_id == a.shift_id)
        assert shift.station == a.station
    # 目标：总最低节省额等于各站最优匹配之和。
    assert plan.total_min_savings == pytest.approx(
        sum(plan.per_station_savings.values())
    )
    assert plan.total_min_savings > 0


def test_plan_prefers_higher_min_savings_assignment():
    # 单站单班两张单，应选最低节省额更高的那张。
    ensemble = FakeEnsemble("东廊")
    shift = MobileShift("东廊-S1", "东廊", 8.0, "周六上午")
    # low 已 46h，+8 被本站上限 50h 截断，有效增益仅 4h；high 从 10h 起增益完整 8h。
    low = PendingOrder("东廊-L", "东廊", 70, 0.9, 46.0, "batch-A")
    high = PendingOrder("东廊-H", "东廊", 70, 0.9, 10.0, "batch-A")
    plan = plan_batch("batch-A", [low, high], [shift], {"东廊": ensemble})
    assert len(plan.assignments) == 1
    assert plan.assignments[0].order_id == "东廊-H"
    assert plan.assignments[0].min_savings > evaluate_assignment(
        low, shift, ensemble
    ).min_savings


# --- 6. 两批并发：先确认者得班，输家按余班重算 ------------------------------
def test_concurrent_confirm_first_winner_takes_shift():
    scenario = small_scenario()
    ensembles = fake_ensembles()
    registry = DispatchRegistry(scenario, ensembles)
    all_shifts = list(scenario.shifts)
    plan_a = plan_batch("batch-A", list(scenario.batch_orders("batch-A")), all_shifts, ensembles)
    plan_b = plan_batch("batch-B", list(scenario.batch_orders("batch-B")), all_shifts, ensembles)
    registry.propose("batch-A", plan_a)
    registry.propose("batch-B", plan_b)

    overlap = set(plan_a.used_shift_ids) & set(plan_b.used_shift_ids)
    assert overlap  # 两批确实抢同一班

    first = registry.confirm("batch-A")
    assert first.status == "confirmed"
    for shift_id in overlap:
        assert registry.ledger()["shift_owner"][shift_id] == "batch-A"

    second = registry.confirm("batch-B")
    # 输家重算方案绝不能再占用已被 A 拿走的班。
    assert not (set(second.plan.used_shift_ids) & overlap)
    assert set(second.lost_shift_ids) == overlap
    assert all(
        owner != "batch-B" for sid, owner in registry.ledger()["shift_owner"].items()
        if sid in overlap
    )


def test_race_under_concurrent_threads_keeps_unique_ownership():
    scenario = small_scenario()
    ensembles = fake_ensembles()
    all_shifts = list(scenario.shifts)

    def make_registry():
        registry = DispatchRegistry(scenario, ensembles)
        for batch in ("batch-A", "batch-B"):
            plan = plan_batch(batch, list(scenario.batch_orders(batch)), all_shifts, ensembles)
            registry.propose(batch, plan)
        return registry

    errors = []

    def worker(batch, barrier, registry):
        barrier.wait()
        try:
            result = registry.confirm(batch)
            if result.status == "needs_reconfirmation":
                registry.confirm(batch, accept_replan=True)
        except Exception as exc:  # pragma: no cover - 并发不应抛错
            errors.append(exc)

    # 多次跑，增加竞态覆盖。
    for _ in range(20):
        registry = make_registry()
        barrier = threading.Barrier(2)
        threads = [
            threading.Thread(target=worker, args=("batch-A", barrier, registry)),
            threading.Thread(target=worker, args=("batch-B", barrier, registry)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        ledger = registry.ledger()
        assert ledger["reconciled"] is True
        owners = list(ledger["shift_owner"].values())
        # 任一班次最多被一个批次占用。
        assert len(owners) == len(set(ledger["shift_owner"]))


# --- 7. 节省下降必须重新确认 ----------------------------------------------
def test_lower_savings_requires_reconfirmation_then_accept():
    scenario = small_scenario()
    ensembles = fake_ensembles()
    registry = DispatchRegistry(scenario, ensembles)
    all_shifts = list(scenario.shifts)
    plan_b = plan_batch("batch-B", list(scenario.batch_orders("batch-B")), all_shifts, ensembles)
    registry.propose("batch-B", plan_b)
    # 预先把 B 想要的班次全部占用，迫使重算且节省下降。
    plan_a = plan_batch("batch-A", list(scenario.batch_orders("batch-A")), all_shifts, ensembles)
    registry.propose("batch-A", plan_a)
    registry.confirm("batch-A")

    result = registry.confirm("batch-B")
    assert result.status == "needs_reconfirmation"
    assert result.reconfirmation_required is True
    assert result.plan.total_min_savings < result.previous_min_savings
    # 未接受重算前，B 不占用任何班次。
    before_accept = registry.ledger()["shift_owner"]
    assert all(owner != "batch-B" for owner in before_accept.values())

    # 不带 accept 再确认，仍被拦下。
    again = registry.confirm("batch-B")
    assert again.status == "needs_reconfirmation"

    accepted = registry.confirm("batch-B", accept_replan=True)
    assert accepted.status == "confirmed"
    assert registry.state("batch-B").confirmed is True


# --- 8. 无班可派沿用原排班 -------------------------------------------------
def test_no_available_shift_uses_original_schedule():
    ensemble = FakeEnsemble("东廊")
    orders = [PendingOrder("东廊-A1", "东廊", 70, 0.9, 12.0, "batch-A")]
    plan = replan_batch("batch-A", orders, [], {"东廊": ensemble})
    assert plan.no_shift_fallback is True
    assert plan.assignments == ()
    assert plan.total_min_savings == 0
    assert plan.used_shift_ids == ()


def test_only_non_positive_options_fall_back():
    # 所有派法节省都为 0 -> 不派班，沿用原排班。
    ensemble = FakeEnsemble("东廊", specs={
        "tweedie": (500.0, 0.0), "hurdle_gamma": (400.0, 0.0),
        "mlp": (600.0, 0.0)})
    shift = MobileShift("东廊-S1", "东廊", 8.0, "周六上午")
    order = PendingOrder("东廊-A1", "东廊", 70, 0.9, 12.0, "batch-A")
    plan = plan_batch("batch-A", [order], [shift], {"东廊": ensemble})
    assert plan.no_shift_fallback is True
    assert plan.total_min_savings == 0


# --- 9. 对账 ---------------------------------------------------------------
def test_ledger_reconciles_shift_ownership_and_savings():
    scenario = small_scenario()
    ensembles = fake_ensembles()
    registry = DispatchRegistry(scenario, ensembles)
    all_shifts = list(scenario.shifts)
    for batch in ("batch-A", "batch-B"):
        plan = plan_batch(batch, list(scenario.batch_orders(batch)), all_shifts, ensembles)
        registry.propose(batch, plan)
    registry.confirm("batch-A")
    b = registry.confirm("batch-B")
    if b.status == "needs_reconfirmation":
        registry.confirm("batch-B", accept_replan=True)

    ledger = registry.ledger()
    assert ledger["reconciled"] is True
    # 班次占用与各批方案完全一致，且无重叠。
    declared = {}
    for batch in ledger["batches"]:
        for a in batch["assignments"]:
            declared[a["shift_id"]] = batch["batch_id"]
    assert declared == ledger["shift_owner"]
    # 总节省 = 各批确认节省之和。
    assert ledger["total_min_savings"] == pytest.approx(
        sum(batch["min_savings"] for batch in ledger["batches"])
    )
    # 未派班次列入 unassigned。
    occupied = set(ledger["occupied_shift_ids"])
    assert set(ledger["unassigned_shift_ids"]) == {
        s.shift_id for s in scenario.shifts
    } - occupied


# --- 10. 真实模型端到端可复现 ----------------------------------------------
def test_demo_scenario_end_to_end_reproducible():
    scenario = build_demo_scenario()
    ensembles_a = train_ensembles(scenario)
    ensembles_b = train_ensembles(scenario)

    def run():
        registry = DispatchRegistry(scenario, ensembles_a)
        all_shifts = list(scenario.shifts)
        for batch in ("batch-A", "batch-B"):
            plan = plan_batch(batch, list(scenario.batch_orders(batch)), all_shifts, ensembles_a)
            registry.propose(batch, plan)
        registry.confirm("batch-A")
        result_b = registry.confirm("batch-B")
        if result_b.status == "needs_reconfirmation":
            registry.confirm("batch-B", accept_replan=True)
        return registry.ledger()

    ledger_one = run()
    # 重新训练（固定种子）后再跑，节省额与归属应一致，保证可复现可对账。
    registry_two = DispatchRegistry(scenario, ensembles_b)
    all_shifts = list(scenario.shifts)
    for batch in ("batch-A", "batch-B"):
        plan = plan_batch(batch, list(scenario.batch_orders(batch)), all_shifts, ensembles_b)
        registry_two.propose(batch, plan)
    registry_two.confirm("batch-A")
    rb = registry_two.confirm("batch-B")
    if rb.status == "needs_reconfirmation":
        registry_two.confirm("batch-B", accept_replan=True)
    ledger_two = registry_two.ledger()

    assert ledger_one["reconciled"] and ledger_two["reconciled"]
    assert ledger_one["shift_owner"] == ledger_two["shift_owner"]
    assert ledger_one["total_min_savings"] == pytest.approx(ledger_two["total_min_savings"])
    # 零元样本确实进入训练。
    assert all(e.n_zero > 0 for e in ensembles_a.values())
