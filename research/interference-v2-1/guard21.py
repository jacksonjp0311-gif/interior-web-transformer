"""Bound one stage using the historical CPU/memory/disk guard and shared workstation lock."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"causal-v1-9"))
import guard19

LIMITS={"fit":9000,"seal":9000}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python",type=Path,required=True)
    ap.add_argument("--campaign",type=Path,required=True)
    ap.add_argument("--stage",choices=LIMITS,required=True)
    ap.add_argument("args",nargs=argparse.REMAINDER)
    a=ap.parse_args()
    if a.args[:1]!=["--"]:
        ap.error("Separate supervisor and worker arguments with --")
    if a.stage=="fit":
        a.campaign.mkdir(exist_ok=False,parents=True)
    guard19.SCRIPTS=dict.fromkeys(LIMITS,"run21.py")
    guard19.LIMITS=dict(LIMITS)
    guard19.TOTAL_SECONDS=sum(LIMITS.values())
    return int(guard19.execute(a.python,a.campaign,a.stage,a.args[1:],package=HERE)["status"]!="complete")

if __name__=="__main__":
    sys.exit(main())
