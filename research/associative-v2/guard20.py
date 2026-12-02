"""Run one CPU worker under the audited v1.9 process-tree resource guard."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "causal-v1-9"))
import guard19

LIMITS = {"fit": 5400, "seal": 5400}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--stage", choices=LIMITS, required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if a.args[:1] != ["--"]:
        parser.error("Use -- before worker arguments")
    # The old guard holds an exclusive workstation lock shared with historical workers.
    # A fresh fit directory excludes reusing or overwriting a previous campaign.
    if a.stage == "fit":
        a.campaign.mkdir(parents=True, exist_ok=False)
    guard19.SCRIPTS = dict.fromkeys(LIMITS, "run20.py")
    guard19.LIMITS = dict(LIMITS)
    guard19.TOTAL_SECONDS = sum(LIMITS.values())
    receipt = guard19.execute(a.python, a.campaign, a.stage, a.args[1:], package=HERE)
    return int(receipt["status"] != "complete")

if __name__ == "__main__":
    sys.exit(main())
