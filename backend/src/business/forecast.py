import numpy as np
from sklearn.linear_model import TweedieRegressor
from sklearn.metrics import mean_absolute_error, mean_tweedie_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("books", "spine_damage", "volunteer_hours")
POWER = 1.5


def matrix(rows):
    return [[row[key] for key in FEATURES] for row in rows]


def predict_costs(rows):
    train = [row for row in rows if row["split"] == "参考"]
    holdout = [row for row in rows if row["split"] == "留出"]
    pending = [row for row in rows if row["split"] == "待处理"]
    if len(train) < 40 or len(holdout) < 15 or not pending:
        raise ValueError("拨备测算需要至少 40 个参考任务、15 个留出任务和待处理任务。")
    if any(row["cost"] is None for row in train + holdout):
        raise ValueError("历史费用必须显式记录，未外请填 0 元。")
    y_train, y_test = (np.array([row["cost"] for row in part]) for part in (train, holdout))
    if np.count_nonzero(y_train) < 8 or np.count_nonzero(y_train == 0) < 8:
        raise ValueError("参考任务需各有至少 8 个零外请和有费用记录。")
    model = make_pipeline(StandardScaler(), TweedieRegressor(power=POWER, alpha=0.06, max_iter=400))
    model.fit(matrix(train), y_train)
    y_hat = model.predict(matrix(holdout))
    metrics = [
        ("参考零费用任务", int(np.count_nonzero(y_train == 0))),
        ("留出 Tweedie deviance", mean_tweedie_deviance(y_test, y_hat, power=POWER)),
        ("恒均值留出 deviance", mean_tweedie_deviance(y_test, np.full(len(y_test), y_train.mean()), power=POWER)),
        ("留出 MAE（元）", mean_absolute_error(y_test, y_hat)),
    ]
    return pending, model.predict(matrix(pending)), metrics
