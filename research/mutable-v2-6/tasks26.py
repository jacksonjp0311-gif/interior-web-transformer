"""Public experimental design only. No targets are passed into the deployed path."""
from panels26 import record

LOADS = (1, 8, 16, 32, 48, 61)


def competitor(book, i, donor=0):
    pool = book["competitors"]
    c = pool[i]
    answer = pool[(i+donor) % len(pool)]["A"]
    return record(book, c["K"], c["R"], answer, c["variant"])


def cases(book, order_only=False):
    for g in book["groups"]:
        j, v = g["group"], g["variant"]
        key, rel, other = g["K"], g["R"], g["J"]
        query = record(book, key, rel, (), v ^ 5)
        steady = record(book, other, rel, (), v ^ 2)
        for a in (0, 1):
            first, last = (g["B"], g["A"]) if a else (g["A"], g["B"])
            u = g["D"] if a and not order_only else g["U"]
            c, x = (g["E"], g["Y"]) if a else (g["C"], g["X"])
            fixed = record(book, other, rel, u, v ^ 3)

            def make(task, values, tail=(), q0=query, target=True):
                history = [fixed] + [record(book, key, rel, value, v ^ (7 if i%2 else 0))
                                     for i, value in enumerate(values)]
                return dict(group=j, task=task, a=a, history=history+list(tail),
                            queries=[q0, steady], targets=[values[-1] if target else None, u])

            if order_only:
                # Identical written chunks as a multiset. Only their order changes.
                row = make("order", [first, last])
                row["history"][2] = record(book, key, rel, last, v)
                yield row
                continue
            yield make("reverse", [first, last])
            yield make("restore", [first, last, first])
            yield make("repeat", [first, first, first, last])
            short, long = sorted((last, c), key=len)
            yield make("grow", [short, long])
            yield make("shrink", [long, short])
            multi = make("relations", [first, last])
            multi["history"].insert(2, record(book, key, g["T"], x, v ^ 1))
            multi["queries"].append(record(book, key, g["T"], (), v ^ 4))
            multi["targets"].append(x)
            yield multi
            yield make("delay32", [first, last], [competitor(book, i) for i in g["delay_order"]])
            yield make("delete", [first, last], [dict(query, delete=True)], target=False)
            missing = record(book, g["absent"], rel, (), v ^ 5)
            yield make("absent", [first, last], q0=missing, target=False)

    if order_only:
        return
    for n in LOADS:
        for a in (0, 1):
            pool = book["competitors"]
            yield dict(group=0, task="load"+str(n), a=a,
                       history=[competitor(book, i, a) for i in range(n)],
                       queries=[record(book, c["K"], c["R"], (), c["variant"] ^ 7) for c in pool[:n]],
                       targets=[pool[(i+a) % len(pool)]["A"] for i in range(n)])


def challenge_cases(book):
    for g in book["groups"]:
        k, r, j, t, v = (g[name] for name in ("K", "R", "J", "T", "variant"))
        for a in (0, 1):
            first, last, answer = (g["B"], g["A"], g["Y"]) if a else (g["A"], g["B"], g["X"])
            q = record(book, k, r, (), v ^ 5)
            start = record(book, k, r, first, v)
            yield dict(group=g["group"], a=a, task="grammar",
                       history=[start, record(book, k, r, last, v ^ 7)], queries=[q], targets=[last])
            yield dict(group=g["group"], a=a, task="compose",
                       history=[start, record(book, j, t, answer, v ^ 3), record(book, k, r, [j], v ^ 7)],
                       queries=[q], targets=[[j], answer], follow_relation=t, follow_variant=v ^ 2)
