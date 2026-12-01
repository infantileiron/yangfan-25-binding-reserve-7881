"""按站重抽历史费用记录（含零元）训练同一组费用模型。

「同一组模型」指每个站点都拟合相同结构、相同超参、相同随机种子的三类模型，
仅训练样本按站点重抽不同：

1. tweedie      —— power=1.5 对数链接 Tweedie GLM（与既有拨备域一致，原生处理零元）；
2. hurdle_gamma —— 零/正二分类 × 正值 Gamma 回归的 hurdle 模型，显式建模零膨胀；
3. mlp          —— 小型多层感知机回归，作为非线性对照。

所有模型都直接消费含零元的样本，零元记录不会被丢弃。
"""
from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, TweedieRegressor
from sklearn.metrics import mean_absolute_error, mean_tweedie_deviance
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin

from .data import DispatchScenario, HistoricalJob

FEATURES = ("books", "spine_damage", "volunteer_hours")
POWER = 1.5
SEED = 261205

# 单站训练的最低样本口径，保证零元与正值都被模型见到。
MIN_HISTORY = 24
MIN_ZERO = 4
MIN_POSITIVE = 4
MIN_HOLDOUT = 8


def vector(row) -> list[float]:
    if isinstance(row, dict):
        return [float(row[key]) for key in FEATURES]
    return [float(getattr(row, key)) for key in FEATURES]


def matrix(rows) -> np.ndarray:
    return np.array([vector(row) for row in rows], dtype=float)


class HurdleGamma(BaseEstimator, RegressorMixin):
    """零膨胀 hurdle：先判是否发生外请，再对正值拟合 Gamma（矩估计）。

    预测值 = P(发生外请) × E(外请费 | 发生)。零元样本同时参与两阶段：
    作为二分类的负类、并从正值 Gamma 的条件均值中自然排除。
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        positive = y > 0
        self.positive_rate_ = float(positive.mean())
        if positive.any():
            self.classifier_ = LogisticRegression(max_iter=1000)
            self.classifier_.fit(X, positive.astype(int))
            values = y[positive]
            mean = float(values.mean())
            var = float(values.var(ddof=0))
            if var <= 1e-9:  # 正值几乎无离散，回退为常数均值
                var = max(mean, 1.0)
            self.gamma_mean_ = mean
            # Gamma(shape, scale) 矩估计，供诊断与潜在抽样使用。
            self.gamma_shape_ = (mean ** 2) / var
            self.gamma_scale_ = var / mean
        else:
            self.classifier_ = None
            self.gamma_mean_ = 0.0
            self.gamma_shape_ = 0.0
            self.gamma_scale_ = 0.0
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.classifier_ is None:
            return np.zeros(len(X))
        probability = self.classifier_.predict_proba(X)[:, 1]
        return probability * self.gamma_mean_


def model_factories(seed: int = SEED) -> dict:
    return {
        "tweedie": lambda: make_pipeline(
            StandardScaler(), TweedieRegressor(power=POWER, alpha=0.06, max_iter=400)
        ),
        "hurdle_gamma": lambda: make_pipeline(StandardScaler(), HurdleGamma()),
        "mlp": lambda: make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(16, 8),
                activation="relu",
                alpha=1e-3,
                max_iter=6000,
                random_state=seed,
            ),
        ),
    }


@dataclass
class StationEnsemble:
    """单站拟合好的同一组模型，连同本站历史志愿时长范围与留出指标。"""

    station: str
    models: dict
    hour_min: float
    hour_max: float
    metrics: dict
    n_history: int
    n_zero: int
    n_positive: int
    holdout_size: int

    def predict(self, row) -> dict[str, float]:
        point = matrix([row])
        # 外请费不可能为负，统一对各模型原始输出做非负截断。
        return {
            name: float(np.clip(model.predict(point)[0], 0.0, None))
            for name, model in self.models.items()
        }


def _holdout_split(rows: list[HistoricalJob]) -> tuple[list, list]:
    """确定性四分之一留出，且尽量保证留出集同时含零元和正值。"""
    holdout, fit = [], []
    for idx, row in enumerate(rows):
        (holdout if idx % 4 == 0 else fit).append(row)
    if holdout and all(r.cost == 0 for r in holdout) and any(r.cost > 0 for r in fit):
        # 交换一条正值进入留出，避免留出全零。
        for idx, row in enumerate(fit):
            if row.cost > 0:
                holdout.append(fit.pop(idx))
                break
    return fit, holdout


def train_ensembles(scenario: DispatchScenario, seed: int = SEED) -> dict[str, StationEnsemble]:
    """对每个站点重抽其历史费用记录（含零元）训练同一组模型。"""
    history_stations = {row.station for row in scenario.history}
    referenced = {row.station for row in scenario.shifts}
    for orders in scenario.batches.values():
        referenced.update(row.station for row in orders)
    missing = sorted(referenced - history_stations)
    if missing:
        raise ValueError(f"以下站点缺少历史费用记录，无法按站训练：{', '.join(missing)}。")

    ensembles: dict[str, StationEnsemble] = {}
    for station in scenario.stations:
        profile = scenario.station(station)
        rows = list(profile.history)
        n_zero = sum(1 for r in rows if r.cost == 0)
        n_positive = len(rows) - n_zero
        if len(rows) < MIN_HISTORY:
            raise ValueError(f"站点「{station}」历史修书单不足 {MIN_HISTORY} 条，无法按站训练。")
        if n_zero < MIN_ZERO or n_positive < MIN_POSITIVE:
            raise ValueError(
                f"站点「{station}」零元/有费用记录各需至少 "
                f"{MIN_ZERO}/{MIN_POSITIVE} 条（当前 {n_zero}/{n_positive}）。"
            )

        fit_rows, holdout_rows = _holdout_split(rows)
        if len(holdout_rows) < MIN_HOLDOUT:
            raise ValueError(f"站点「{station}」留出样本不足 {MIN_HOLDOUT} 条。")

        X_fit, y_fit = matrix(fit_rows), np.array([r.cost for r in fit_rows], dtype=float)
        X_test, y_test = matrix(holdout_rows), np.array([r.cost for r in holdout_rows], dtype=float)

        factories = model_factories(seed)
        fitted, metrics = {}, {}
        for name, factory in factories.items():
            model = factory()
            with warnings.catch_warnings():
                # 小样本下 MLP 可能不收敛，属预期；以留出指标判断质量，不刷告警。
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X_fit, y_fit)
            y_hat = np.clip(model.predict(X_test), 0.0, None)
            # Tweedie deviance 要求预测严格为正，零预测用极小正下限替代。
            y_hat_pos = np.maximum(y_hat, 1e-6)
            metrics[name] = {
                "holdout_mae": float(mean_absolute_error(y_test, y_hat)),
                "holdout_tweedie_deviance": float(
                    mean_tweedie_deviance(y_test, y_hat_pos, power=POWER)
                ),
            }
            fitted[name] = model

        hours = [r.volunteer_hours for r in rows]
        ensembles[station] = StationEnsemble(
            station=station,
            models=fitted,
            hour_min=float(min(hours)),
            hour_max=float(max(hours)),
            metrics=metrics,
            n_history=len(rows),
            n_zero=n_zero,
            n_positive=n_positive,
            holdout_size=len(holdout_rows),
        )
    return ensembles
