from collections import defaultdict


def allocate(pending, estimates, budget):
    priority = sorted(zip(pending, estimates), key=lambda pair: (
        -pair[0]["spine_damage"], -pair[1], pair[0]["sample_id"]))
    balance = int(budget)
    result = []
    for row, predicted in priority:
        forecast = round(float(predicted))
        if forecast < 80:
            decision, reserved = "站点统筹", 0
        elif forecast <= balance:
            decision, reserved = "已拨", forecast
        else:
            decision, reserved = "额度待议", 0
        balance -= reserved
        result.append({"sample_id": row["sample_id"], "station": row["station"],
                       "spine_damage": row["spine_damage"], "forecast": forecast,
                       "reserved": reserved, "decision": decision})
    return result, balance


def project_handoff(result):
    rows = result["rows"]
    grouped = defaultdict(lambda: {"reserved": 0, "to_discuss": [], "station_managed": []})
    for row in rows:
        station = grouped[row["station"]]
        station["reserved"] += row["reserved"]
        if row["decision"] == "额度待议":
            station["to_discuss"].append(row["sample_id"])
        if row["decision"] == "站点统筹":
            station["station_managed"].append(row["sample_id"])
    return {"rows": rows, "stations": dict(sorted(grouped.items())),
            "remaining": next(metric["value"] for metric in result["metrics"] if metric["label"] == "拨备余额（元）")}
