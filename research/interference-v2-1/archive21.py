"""Verify byte-level public evidence without loading Qwen, tensors or an optimizer."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def audit():
    expected=json.loads((HERE/"evidence_sha256.json").read_bytes())
    actual={p.relative_to(HERE).as_posix():digest(p) for p in sorted((HERE/"results").rglob("*")) if p.is_file()}
    if expected!=actual or not actual: raise ValueError("Published evidence mismatch")
    if "results/freeze.json" in actual:
        fr=json.loads((HERE/"results/freeze.json").read_bytes())
        sel=json.loads((HERE/"results/fit/selection.json").read_bytes())
        if fr["selection_sha256"]!=actual["results/fit/selection.json"] or fr["checkpoints"]!=sel["checkpoints"]:
            raise ValueError("Published selection mismatch")
    print("Verified",len(actual),"files")

if __name__=="__main__": audit()
