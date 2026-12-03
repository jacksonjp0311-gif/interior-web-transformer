"""Replay the public numerical receipts without opening local model assets."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from archive25 import HERE, audit, read


def replay():
    summary = audit("--history" in sys.argv)
    with tempfile.TemporaryDirectory() as tmp:
        for script,stage,report in [
                ("audit_selector25","fit","roles_fit"),("verify_dev25","fit","development"),
                ("audit_selector25","seal","roles_seal"),("verify25","seal","primary"),
                ("controls25","seal","controls"),("diagnostics25","seal","DIAGNOSTICS")]:
            md = report=="DIAGNOSTICS"
            destination = Path(tmp)/(report+(".md" if md else ".json"))
            subprocess.run([sys.executable,"-B",str(HERE/(script+".py")),"--archive",str(HERE/"results"/stage),
                            "--panels",str(HERE/"panels"),"--out",str(destination)],check=True,stdout=subprocess.PIPE)
            if md:
                if destination.read_text(encoding="utf8")!=(HERE/"DIAGNOSTICS.md").read_text(encoding="utf8"):
                    raise ValueError("Diagnostic report replay differs")
            elif read(destination)!=read(HERE/"results"/destination.name):
                raise ValueError(f"Recount differs for {report}")
        from revision25 import render
        if render(HERE)!=(HERE/"REVISION.md").read_text(encoding="utf8"):
            raise ValueError("Revision analysis differs")
        for script,name in [("report25","QUALIFICATION.md"),("costs25","COSTS.md")]:
            destination=Path(tmp)/name
            subprocess.run([sys.executable,"-B",str(HERE/(script+".py")),str(HERE/"results"),str(destination)],check=True)
            if destination.read_text(encoding="utf8")!=(HERE/name).read_text(encoding="utf8"):
                raise ValueError(name+" differs")
    return summary


if __name__=="__main__":
    print(json.dumps(replay()))
