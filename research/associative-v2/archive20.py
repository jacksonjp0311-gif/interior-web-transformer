"""Verify every published result byte against its manifest, including the selection."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def audit():
    manifest = json.loads((HERE / "evidence_sha256.json").read_bytes())
    current = {p.relative_to(HERE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((HERE/"results").rglob("*")) if p.is_file()}
    if not current or current != manifest:
        raise ValueError("Public evidence manifest mismatch")
    freeze = json.loads((HERE/"results/freeze.json").read_bytes()) if "results/freeze.json" in current else None
    if freeze:
        if freeze["selection_sha256"] != current["results/fit/selection.json"]:
            raise ValueError("Selected development artifact does not match the public freeze")
        selection = json.loads((HERE/"results/fit/selection.json").read_bytes())
        if freeze["checkpoints"] != selection["checkpoints"]:
            raise ValueError("Selected checksums disagree")
    print("Verified",len(current),"archived files")

if __name__=="__main__":
    audit()
