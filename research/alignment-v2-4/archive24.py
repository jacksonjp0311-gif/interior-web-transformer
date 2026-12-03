"""Verify all published numeric evidence bytes and their staged provenance."""
from pathlib import Path
import hashlib
import json

from paths24 import HERE, V21, V22


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check():
    root = HERE/"results"
    files = {p.relative_to(HERE).as_posix():sha(p) for p in root.rglob("*") if p.is_file()}
    if not files or files!=read(HERE/"evidence_sha256.json"):
        raise ValueError("Missing or inconsistent result artifact")
    for name,digest in read(HERE/"panels/sha256.json").items():
        if sha(HERE/"panels"/name)!=digest:
            raise ValueError("Panel checksum mismatch")
    freeze = read(root/"freeze.json")
    for name in ("reset","selection"):
        if sha(root/"fit"/(name+".json"))!=freeze[name+"_sha256"]:
            raise ValueError("Fit receipt does not match the candidate freeze")
    for rec in freeze["all_checkpoints"].values():
        if read(root/"local_tensor_hashes.json")[rec["file"]]!=rec["sha256"]:
            raise ValueError("Changed checkpoint receipt")
    total = 0.
    for stage,limit in (("fit",10800),("seal",14400)):
        env = read(root/stage/"environment.json")
        if any(env[key]!=read(pkg/"results/freeze.json")["checkpoints"]
               for key,pkg in (("v21_checkpoints",V21),("v22_checkpoints",V22))):
            raise ValueError("Historical model mismatch")
        if stage=="fit" and env["stage_commit"]!=freeze["protocol_commit"]:
            raise ValueError("Different fit commit")
        r = read(root/stage/"resource.json")
        total += r["wall_seconds"]
        if (r["status"]!="complete" or r["exit_code"] or r["peak_bytes"]>=48*1024**3
            or r["campaign_bytes_before_receipt"]>=1024**3 or not 0<r["logical_cpus"]<=8
            or not 0<r["wall_seconds"]<=limit or total>25200):
            raise ValueError("Invalid resource receipt")
        if read(root/stage/"reset.json")["status"]!="PASS":
            raise ValueError("Reset check failed")
    summary = read(root/"seal/summary.json")
    if summary["raw_sha256"]!=sha(root/"seal/qualification.jsonl.gz"):
        raise ValueError("Raw prediction digest mismatch")
    return {"files":len(files),"decision":summary["status"],"wall_seconds":total}


if __name__=="__main__":
    print(json.dumps(check()))
