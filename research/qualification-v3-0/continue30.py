"""Continue only from a complete pre-scoring freeze, never from partial qualification."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"causal-v1-9"))
import guard19


def allowance(campaign):
    prior=campaign/"seal"
    resource=json.loads((prior/"resource.json").read_bytes())
    if (resource["stage"]!="seal" or resource["status"]!="worker_failed" or
        resource["exit_code"]!=1 or resource["peak_bytes"]>=48*1024**3 or
        any((prior/item).exists() for item in ("fresh","historical","stage1.json","summary.json")) or
        (prior/"freeze.json").read_bytes()!=(HERE/"results/freeze.json").read_bytes()):
        raise ValueError("Expected the pre-evaluation stop and exact frozen selection")
    progress=[json.loads(s)["key"] for s in (prior/"progress.jsonl").read_bytes().splitlines()]
    if progress!=[f"fit/{seed}/step-{i}" for seed in (201,202) for i in (0,8,16,32,48,64)]+["frozen"]:
        raise ValueError("Unexpected prior progress")
    return 16200-math.ceil(max(373.562,resource["wall_seconds"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("resume",),required=True)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--python",type=Path,required=True)
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.args[:1]!=["--"]:
        p.error("Separate worker arguments with --")
    remaining=allowance(a.campaign)
    guard19.LIMITS={"resume":remaining}
    guard19.TOTAL_SECONDS=remaining
    guard19.SCRIPTS={"resume":"resume30.py"}
    sys.exit(int(guard19.execute(a.python,a.campaign,a.stage,a.args[1:],package=HERE)["status"]!="complete"))
