"""Teacher-only interventions in intact Qwen. No packet, adapter or external decoder."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


# One physical vector at each listed layer and position. Prefix/full placements
# are privileged controls; only query-suffix placements are candidates.
@dataclass(frozen=True)
class Interface:
    layers: tuple
    placement: str = "answer"
    role: str = "candidate"

    @property
    def name(self):
        return "+".join(f"L{n}" for n in self.layers) + "." + self.placement

    @property
    def width(self):
        return 2 if self.placement == "last2" else 1

    def positions(self, length, prefix):
        if self.placement == "all":
            return tuple(range(length))
        if self.placement == "prefix":
            return tuple(range(prefix))
        return tuple(range(length - self.width, length))


WIRING = (Interface((40,), role="wiring"), Interface((34,), "all", "wiring"))
CANDIDATES = tuple(Interface((k,)) for k in (7, 14, 21, 28, 34)) + (
    Interface((28,), "last2"), Interface((34,), "last2"),
    Interface((28, 34)), Interface((28, 34), "last2"))
PREFIX = Interface((34,), "prefix", "diagnostic")
SEED = 190307
TOLERANCE = 1e-3
MAX_LANES = 8
TOKEN_LIMIT = 192


def inputs(book):
    cases = {}
    for group in book["groups"]:
        values = group["values"]
        for task, keys in (("single", (0,)), ("crossed", (0, 1))):
            for query in keys:
                question = group["questions"][query]
                if len(question) < 2:
                    raise ValueError("Last-two patch needs two actual query positions")
                for assignment in (0, 1):
                    history = group["storage"][str(assignment)][task]
                    key = (group["group"], task, query, assignment)
                    if key in cases:
                        raise ValueError("Duplicate trial")
                    cases[key] = {
                        "intact": tuple(history + question),
                        "reset": tuple([group["pad"]] * len(history) + question),
                        "prefix": len(history), "target": values[query ^ assignment],
                        "foil": values[1 ^ query ^ assignment],
                        "candidates": group["candidates"],
                    }
                left, right = (cases[(group["group"], task, query, a)] for a in (0, 1))
                if left["reset"] != right["reset"]:
                    raise ValueError("Reciprocal assignments require identical positioned reset")
    return cases


def batches(items, signature, length):
    bins = defaultdict(list)
    for i in items:
        bins[signature(i)].append(i)
    for group in bins.values():
        n = length(group[0])
        limit = min(MAX_LANES, max(1, TOKEN_LIMIT // n))
        if n > TOKEN_LIMIT:
            raise ValueError("Registered prompt exceeds the teacher token ceiling")
        for offset in range(0, len(group), limit):
            yield group[offset:offset + limit]


def capture(engine, cases):
    sequences = {c[k] for c in cases.values() for k in ("intact", "reset")}
    cache = {}
    for batch in batches(sorted(sequences), len, len):
        logits, states = engine.call(torch.tensor(batch, dtype=torch.long), capture=True)
        for i, seq in enumerate(batch):
            cache[seq] = (logits[i].detach().float().cpu().clone(), {
                layer: states[layer][i].detach().float().cpu().clone()
                for layer in (7, 14, 21, 28, 34, 40)})
    return cache


def score(logits, case):
    row = logits.detach().float().cpu()
    if row.ndim != 1 or not torch.isfinite(row).all():
        raise ValueError("Invalid native vocabulary scores")
    y, f = case["target"], case["foil"]
    candidates = torch.tensor(case["candidates"], dtype=torch.long)
    return {"winner": int(row.argmax()), "candidate_winner": int(candidates[row[candidates].argmax()]),
            "true_logit": float(row[y]), "foil_logit": float(row[f]), "margin": float(row[y]-row[f])}


def emit(stream, key, case, site, arm, numbers):
    group, task, query, assignment = key
    row = dict(group=group, task=task, query=query, assignment=assignment,
               target=case["target"], foil=case["foil"], site=site, arm=arm, **numbers)
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def values_for(cache, case, site, arm, positions, trial):
    source = cache[case["intact"]][1]
    base = cache[case["reset"]][1]
    ix = torch.tensor(positions, dtype=torch.long)
    donor = torch.stack([source[n][ix] for n in site.layers])
    reset = torch.stack([base[n][ix] for n in site.layers])
    if arm == "correct":
        return donor
    if arm == "same":
        return reset
    if arm == "zero":
        return torch.zeros_like(reset)
    if arm != "random":
        raise ValueError(arm)
    seed = int.from_bytes(sha256(str((SEED, site.name, trial)).encode()).digest()[:8], "little")
    noise = torch.randn(reset.shape, generator=torch.Generator().manual_seed(seed), dtype=reset.dtype)
    return reset + noise * ((donor - reset).norm() / noise.norm().clamp_min(1e-30))


def measure(engine, cases, cache, site, stream):
    all_scores = {key: {} for key in cases}
    tasks = []
    for key, case in cases.items():
        positions = site.positions(len(case["reset"]), case["prefix"])
        for arm in ("correct", "random", "same", "zero"):
            # Same and zero patches can be reused across reciprocal assignments:
            # they have exactly the same reset tokens, positions and replacement.
            if key[3] == 0 or arm in ("correct", "random"):
                tasks.append((key, arm, positions))
    for batch in batches(tasks, lambda x: (len(cases[x[0]]["reset"]), x[2]), lambda x: len(cases[x[0]]["reset"])):
        positions = batch[0][2]
        ids = torch.tensor([cases[k]["reset"] for k, _, _ in batch], dtype=torch.long)
        stacked = torch.stack([values_for(cache, cases[k], site, arm, positions, k) for k, arm, _ in batch])
        patch = {f"L{n}.post_mlp": {"positions": torch.tensor(positions), "values": stacked[:, i]}
                 for i, n in enumerate(site.layers)}
        logits, _ = engine.call(ids, patch=patch, capture=False)
        for row, (key, arm, _) in zip(logits, batch, strict=True):
            case = cases[key]
            twin = (*key[:3], 1 - key[3])
            def record(recipient, role, reused):
                data = score(row, cases[recipient])
                if role == "same":
                    data["max_reset_logit_error"] = float((row.cpu()-cache[case["reset"]][0]).abs().max())
                if role == "correct" and site.role == "wiring":
                    data["max_donor_logit_error"] = float((row.cpu()-cache[case["intact"]][0]).abs().max())
                data["same_forward_as_reciprocal"] = reused
                all_scores[recipient][role] = data
                emit(stream, recipient, cases[recipient], site.name, role, data)
            record(key, arm, False)
            if arm == "correct":
                # The other assignment supplies the exactly matched wrong donor.
                record(twin, "wrong", True)
            elif arm in ("same", "zero"):
                record(twin, arm, True)
        stream.flush()
    return all_scores


def cluster(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("Invalid group mean")
    draws = np.random.default_rng(SEED).integers(0, len(x), (10000, len(x)))
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025, .975])
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)]}


def judge(cases, baseline, results):
    reports = {}
    for task in ("single", "crossed"):
        groups = defaultdict(list)
        for key, case in cases.items():
            if key[1] == task:
                groups[key[0]].append((case, *baseline[key], results[key]))
        good, deltas, rs = [], [], []
        bad = {arm: [] for arm in ("random", "zero", "wrong")}
        same_ok = True
        for members in groups.values():
            if len(members) != (2 if task == "single" else 4):
                raise ValueError("Incomplete reciprocal trial group")
            success, delta = [], []
            violations = {a: [] for a in bad}
            for case, intact, reset, patch in members:
                denom = intact["margin"] - reset["margin"]
                gain = patch["correct"]["margin"] - reset["margin"]
                ratio = gain / denom if denom > .5 else None
                if ratio is not None:
                    rs.append(ratio)
                success.append(ratio is not None and ratio >= .5 and
                               patch["correct"]["winner"] == intact["winner"] == case["target"])
                delta.append(gain)
                same_ok &= (patch["same"]["max_reset_logit_error"] <= TOLERANCE and
                            patch["same"]["winner"] == reset["winner"])
                for arm in bad:
                    violations[arm].append(patch[arm]["winner"] == case["target"])
            good.append(all(success))
            deltas.append(float(np.mean(delta)))
            for arm in bad:
                bad[arm].append(any(violations[arm]))
        passed = bool(np.mean(good) >= .8 and same_ok and all(np.mean(b) <= .1 for b in bad.values()))
        reports[task] = {"group_success": int(sum(good)), "groups": len(good), "group_success_rate": cluster(good),
                         "wrong_target_groups": {a: int(sum(b)) for a,b in bad.items()},
                         "same_reset_exact_within_tolerance": bool(same_ok), "margin_gain_logits": cluster(deltas),
                         "positive_denominators": len(rs), "mean_eligible_R": float(np.mean(rs)) if rs else None,
                         "passes": passed}
    return reports


def synergy(cases, baseline, results):
    out = {}
    for placement in ("answer", "last2"):
        joint, a, b = [Interface(layers, placement).name for layers in ((28,34), (28,), (34,))]
        if not all(k in results for k in (joint, a, b)):
            continue
        for task in ("single", "crossed"):
            by_group = defaultdict(list)
            for k in cases:
                if k[1] != task:
                    continue
                # J = (m_joint - m_0) - (m_a - m_0) - (m_b - m_0).
                term = (results[joint][k]["correct"]["margin"] - results[a][k]["correct"]["margin"]
                        - results[b][k]["correct"]["margin"] + baseline[k][1]["margin"])
                by_group[k[0]].append(term)
            out[f"{placement}/{task}"] = cluster([np.mean(vals) for vals in by_group.values()])
    return out


def run_sweep(engine, book, dest):
    if book.get("split") != "dev" or len(book["groups"]) != 12:
        raise ValueError("Teacher development requires the twelve registered development groups")
    dest = Path(dest)
    raw = dest / "teacher_predictions.jsonl"
    summary = dest / "teacher_summary.json"
    if raw.exists() or summary.exists():
        raise FileExistsError("Teacher output must be fresh")
    cases = inputs(book)
    report = {"status": "BLOCKED", "selected": None, "sites": {}, "wiring": {}, "synergy": {}}
    baseline, results = {}, {}
    with raw.open("x", encoding="utf-8", newline="\n") as stream:
        try:
            cache = capture(engine, cases)
            for k,c in cases.items():
                baseline[k] = [score(cache[c[arm]][0], c) for arm in ("intact", "reset")]
                for arm, data in zip(("intact", "reset"), baseline[k]):
                    emit(stream, k, c, "baseline", arm, data)
            stream.flush()
            for site in (*WIRING, *CANDIDATES, PREFIX):
                measurements = measure(engine, cases, cache, site, stream)
                if site.role == "wiring":
                    ok = all(r["correct"]["max_donor_logit_error"] <= TOLERANCE and
                             r["correct"]["winner"] == baseline[k][0]["winner"]
                             for k, r in measurements.items())
                    report["wiring"][site.name] = bool(ok)
                    if not ok:
                        report["reason"] = "wiring_failure"
                        break
                else:
                    results[site.name] = measurements
                    report["sites"][site.name] = judge(cases, baseline, measurements)
            else:
                eligible = [s for s in CANDIDATES if all(v["passes"] for v in report["sites"][s.name].values())]
                report["status"] = "PASS" if eligible else "HOLD"
                report["reason"] = "qualified_teacher_interface" if eligible else "no_qualifying_teacher_interface"
                if eligible:
                    selected = min(eligible, key=lambda s: (len(s.layers)*s.width, s.layers))
                    report["selected"] = {"name": selected.name, "layers": list(selected.layers),
                                          "width": selected.width, "vectors": len(selected.layers)*selected.width}
        except TimeoutError:
            report["reason"] = "teacher_budget_incomplete"
    report["synergy"] = synergy(cases, baseline, results)
    with summary.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report
