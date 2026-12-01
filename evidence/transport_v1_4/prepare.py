"""Generate the fixed v1.4 memory/transport panels without importing any model code."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = {"A":20270411, "B":20270412}
STARTS = {"A":32768, "B":32800}
OLD_PANEL = "ff5849eafcf5fc701f0b86bc92540d7fa005b291eebd935b5acd1d72f9caa6c1"


def neutral_pools(rep, historical):
    start = 40001 + 1024*rep
    return tuple([i for i in range(n,n+512) if i not in historical] for n in (start,start+512))


def build():
    previous = HERE.parent/"first_writer_v1_3"
    spec = importlib.util.spec_from_file_location("private_copy_of_panel_builder",previous/"prepare.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    used, banned, previous_receipt = builder.historical_inputs(HERE.parent)
    raw = (previous/"panels.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != OLD_PANEL:
        raise ValueError("Unexpected earlier panel")
    old = json.loads(raw)
    for group in ("keyed","positive","references"):
        for row in old[group]:
            for field in ("history","delay","query"):
                used.update(row.get(field,[]))
    banned.update(tuple(row["history"][1:]) for row in old["positive"])
    if len(banned) != 218 or used.intersection(range(STARTS["A"],STARTS["B"]+32)):
        raise ValueError("Unexpected prior token or copy-panel overlap")
    # Configure an isolated instance of the immutable balanced-panel sampler and its validator.
    builder.SEEDS, builder.UNSEEN, builder.neutrals = SEEDS, STARTS, neutral_pools
    provenance = dict(previous_panel_sha256=OLD_PANEL, historical_id_count=len(used),
                      excluded_copy_triples=len(banned), earlier_inputs=previous_receipt["source_sha256"])
    panel = builder.make_panels(used,banned,provenance)
    panel["metadata"].update(design="v1.4.0", query_position=0, query_after="history",
                             delay_field_used=False, transport_rank=4, source_splices=[1,3,5])
    return builder.encode(panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    target = parser.parse_args().out
    data = build()
    with target.open("xb") as stream:
        stream.write(data)
    print(hashlib.sha256(data).hexdigest())
