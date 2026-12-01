from .forecast import predict_costs
from .handoff import allocate


def analyze(rows, parameter):
    if not float(parameter).is_integer():
        raise ValueError("批次拨备必须使用整元金额。")
    pending, estimates, metrics = predict_costs(rows)
    result, balance = allocate(pending, estimates, parameter)
    metrics.extend([("拨备余额（元）", balance), ("站点待议任务数", sum(row["decision"] == "额度待议" for row in result))])
    return {
        "rows": result,
        "summary": f"{len(result)} 项社区修书任务，拨备余额 {balance} 元。",
        "metrics": [{"label": name, "value": round(float(value), 4)} for name, value in metrics],
        "notes": ["候估金额用于周初内部拨备。实际收据单独核销。"],
    }
