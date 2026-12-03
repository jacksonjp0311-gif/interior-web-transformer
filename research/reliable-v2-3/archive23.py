"""Check exact archived bytes, data splits and hashes for both frozen stages."""
import hashlib
import json
from pathlib import Path
from paths23 import HERE,V21,V22

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify():
    root=HERE/"results"
    manifest=read(HERE/"evidence_sha256.json")
    actual={p.relative_to(HERE).as_posix():digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    if not actual or actual!=manifest:raise ValueError("Evidence file set or content differs")
    for name,h in read(HERE/"panels/sha256.json").items():
        if digest(HERE/"panels"/name)!=h:raise ValueError("Panel mismatch")
    selection=read(root/"fit/selection.json")
    if selection.get("ready_for_seal"):
        freeze=read(root/"freeze.json")
        frozen_old=read(V21/"results/freeze.json")["checkpoints"]
        for k in ("selection","reset"):
            if digest(root/"fit"/(k+".json"))!=freeze[k+"_sha256"]:raise ValueError("Fit freeze mismatch")
        if any(freeze[k]!=selection[k] for k in ("checkpoints","opposite_checkpoints")):raise ValueError("Changed candidate")
        for stage in ("fit","seal"):
            env=read(root/stage/"environment.json")
            if env["v21_checkpoints"]!=frozen_old or env["v22_checkpoints"]!=read(V22/"results/freeze.json")["checkpoints"]:raise ValueError("Changed v2.1 checkpoint")
        summary=read(root/"seal/summary.json")
        if summary["raw_sha256"]!=digest(root/"seal/qualification.jsonl.gz"):raise ValueError("Score archive mismatch")
        for s,ck in freeze["checkpoints"].items():
            if (summary["provenance"][s]["selected_sha256"]!=ck["sha256"] or
                summary["provenance"][s]["matched_sha256"]!=freeze["opposite_checkpoints"][s]["sha256"]):raise ValueError("Selected identity")
    return len(actual)

if __name__=="__main__": print("Verified", verify(), "v2.3 result files")
