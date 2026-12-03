"""Serial, offline v2.4 stages under the same workstation lock as earlier studies."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"causal-v1-9"))
import guard19

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("fit","seal"),required=True)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--python",type=Path,required=True)
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.args[:1]!=["--"]:p.error("Separate supervisor and worker options with --")
    if a.stage=="fit":a.campaign.mkdir(exist_ok=False,parents=True)
    guard19.LIMITS={"fit":10800,"seal":14400}
    guard19.TOTAL_SECONDS=sum(guard19.LIMITS.values())
    guard19.SCRIPTS=dict.fromkeys(guard19.LIMITS,"run24.py")
    sys.exit(int(guard19.execute(a.python,a.campaign,a.stage,a.args[1:],package=HERE)["status"]!="complete"))
