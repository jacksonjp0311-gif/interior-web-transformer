"""Frozen schedules. The runner supplies only current ids to deployment."""
import paths30
from tasks26 import cases as old_cases, competitor
from panels26 import record

LOADS = (1, 2, 4, 8, 16, 32, 48, 61)


def cases(book):
    for case in old_cases(book):
        if not case["task"].startswith("load"):
            yield case
    pool = book["competitors"]
    for n in LOADS:
        for a in (0, 1):
            yield dict(group=0, task="load"+str(n), a=a,
                       history=[competitor(book, j, a) for j in range(n)],
                       queries=[record(book, c["K"], c["R"], (), c["variant"] ^ 7) for c in pool[:n]],
                       targets=[pool[(i+a)%len(pool)]["A"] for i in range(n)])
