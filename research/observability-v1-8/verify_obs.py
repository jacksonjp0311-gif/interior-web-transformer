"""Replay archived v1.8 decisions without loading Qwen.

The script recomputes causal-site judgments and the campaign decision from the
saved rows. It does not refit a probe and it does not change a threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import gates
from preregistered import FILENAMES


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_panels(directory):
    manifest = json.loads((directory / "panel_sha256.json").read_text(encoding="utf-8"))
    found = {}
    for name in FILENAMES.values():
        path = directory / name
        actual = digest(path)
        if actual != manifest[name]:
            raise SystemExit(f"Panel hash mismatch for {name}")
        found[name] = actual
    return found


def causal_reports(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["site"]].append(row["record"])
    return {site: gates.causal_site(records, site) for site, records in sorted(grouped.items())}


def load_jsonl(path):
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--causal", type=Path)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    panels = check_panels(args.panels)
    report = {"panels": panels}
    if args.causal:
        report["causal"] = causal_reports(load_jsonl(args.causal))
    if args.decision:
        report["decision"] = json.loads(args.decision.read_text(encoding="utf-8"))["status"]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
