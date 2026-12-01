"""Generate the v1.5 synthetic streams entirely from public pinned inputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
SEEDS = {"A": 20270511, "B": 20270512}
STARTS = {"A": 65536, "B": 65568}
PINS = {
    "first_writer_v1_3": "ff5849eafcf5fc701f0b86bc92540d7fa005b291eebd935b5acd1d72f9caa6c1",
    "transport_v1_4": "a4831c3433b4048fa60daa37bd398a49b08e7e4bc726c5f5f460b04b62f95c99",
}

def pools(i, used):
    first = 70001 + i * 1024
    return tuple([x for x in range(start, start + 512) if x not in used]
                 for start in (first, first + 512))

def build():
    evidence = HERE.parent
    path = evidence / "first_writer_v1_3" / "prepare.py"
    spec = importlib.util.spec_from_file_location("isolated_frozen_sampler", path)
    sampler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    used, banned, hist = sampler.historical_inputs(evidence)
    for version, digest in PINS.items():
        raw = (evidence / version / "panels.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Historical panel mismatch: " + version)
        panel = json.loads(raw)
        for name in ("keyed", "references", "positive"):
            for row in panel[name]:
                for field in ("history", "delay", "query"):
                    used.update(row.get(field, []))
        banned.update(tuple(r["history"][1:]) for r in panel["positive"])
    if used.intersection(range(STARTS["A"], STARTS["B"] + 32)) or len(banned) != 250:
        raise ValueError("Historical exclusions differ")
    sampler.SEEDS, sampler.UNSEEN, sampler.neutrals = SEEDS, STARTS, pools
    provenance = dict(panel_sha256=PINS, earlier_input_sha256=hist["source_sha256"],
                      excluded_copy_triples=len(banned), archived_token_count=len(used))
    panel = sampler.make_panels(used, banned, provenance)
    for i, rep in enumerate(SEEDS):
        rows = [r for r in panel["references"] if r["replicate"] == rep]
        history_ids = {t for r in rows for t in r["history"]}
        ref_neutrals = [x for x in pools(i, used)[1] if x not in history_ids]
        delays = random.Random(SEEDS[rep] + 222).sample(ref_neutrals, 6)
        for row in rows:
            j = row["ref_id"] % 3
            row["delay"] = delays[2*j:2*j+2]
    panel["metadata"].update(design="v1.5.0", query_position=0, delay_chunks=[0,2],
                             delay_tokens_per_chunk=1, delay_state_arms=["frozen","ordinary"])
    return sampler.encode(panel)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    data = build()
    with out.open("xb") as dest:
        dest.write(data)
    print(hashlib.sha256(data).hexdigest())
