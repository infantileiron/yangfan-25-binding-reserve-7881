import math
from random import Random

STATIONS = ("东廊", "北埠", "桥南", "松岭", "西桥", "内湾")


def payout(rng, books, damage, hours):
    expected = math.exp(4.65 + 0.019 * books + 1.15 * damage - 0.047 * hours)
    rate = math.sqrt(expected) / 12
    limit = math.exp(-rate)
    event_count, product = 0, rng.random()
    while product > limit:
        event_count += 1
        product *= rng.random()
    return round(sum(rng.gammavariate(1.0, expected / rate) for _ in range(event_count)), 2)


def demo_rows():
    rng = Random(251129)
    rows = []
    for split, tag, count in (("参考", "T", 260), ("留出", "H", 80), ("待处理", "P", 8)):
        for idx in range(count):
            if tag == "P":
                books, damage, hours = [(76,.94,16),(55,.84,12),(87,.73,18),(60,.62,11),
                                        (63,.52,14),(28,.42,17),(28,.31,36),(9,.04,55)][idx]
                cost = None
            else:
                books, damage, hours = rng.randint(8, 90), round(rng.random(), 3), rng.randint(9, 54)
                cost = payout(rng, books, damage, hours)
            rows.append({"sample_id": f"PG-{tag}{idx + 1:02d}", "split": split,
                         "station": STATIONS[idx % len(STATIONS)], "books": books,
                         "spine_damage": damage, "volunteer_hours": hours, "cost": cost})
    return rows
