"""Development-only fixed-basis counterfactuals and independent receipt recount."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from cone23 import (BOX, BUFFER, CUT_ROUNDS, KAPPA, RADIUS, TRUST_MIN, WIDTHS,
                    boundary, factors, nearest, solve)
from oracle22 import build_group, projected, score, write_obj

HEAD_ATOL = .001
GROUPS = 8
BUDGET_SECONDS = 3600


def books_ok(train, dev):
    if train["split"] != "train" or dev["split"] != "dev":
        raise ValueError("Only independent training and monitoring books may enter geometry")
    if set(v for g in train["groups"] for v in g["values"]) & set(v for g in dev["groups"] for v in g["values"]):
        raise ValueError("Development identities overlap")
    for book in (train, dev):
        groups = book["groups"][:GROUPS]
        if len({g["group"] for g in groups}) != GROUPS:
            raise ValueError("Missing or duplicate geometry groups")


def key(row):
    return tuple(row[k] for k in ("seed", "group", "assignment", "query", "width"))


def add_region(row, table, F, Q, trust, support):
    k = row["width"]
    rows = table[row["target"], :k+1] - table[support, :k+1]
    return {**{v: row[v] for v in ("seed", "group", "assignment", "query", "width", "target", "split")},
            "rival_ids": support, "intercepts": rows[:, 0].tolist(), "slopes": rows[:, 1:].tolist(),
            "residual_factor": F.tolist(), "displacement_factor": Q.tolist(), "trust": trust.tolist(),
            "box": BOX, "radius": RADIUS, "trust_min": TRUST_MIN, "kappa": KAPPA,
            "coeff": row["coeff"]}


def measure(runtime, group, split, seed, a, q, h, B, table, eps, base_coeff, baseline, reset_parity,
            deadline, sample, destination):
    import torch
    target = int(group["values"][a ^ q])
    if int(group["facts"][str(a)][q][-1]) != target:
        raise ValueError("Crossed fact label is inconsistent with the stored statement")
    h64, B64 = h.double().numpy(), B.double().numpy()
    factor, dose_factor, signed_alignment = factors(h64, B64, eps)
    warm = base_coeff.double().numpy()
    solutions = []
    for k in WIDTHS:
        F, Q, trust = factor[:, :k+1], dose_factor[:, :k], signed_alignment[:k]
        warm = np.pad(warm[:k], (0, max(0, k-len(warm))))
        solution = solve(table, target, F, Q, trust, warm, deadline)
        c = np.asarray(solution["coeff"])
        den, dose, align = boundary(c, F, Q, trust)
        ideal = h64 + B64[:, :k] @ c
        explicit_ratio = np.sqrt((ideal @ ideal + len(h64)*eps)/(h64 @ h64 + len(h64)*eps))
        if abs(den - explicit_ratio) > 1e-10:
            raise ArithmeticError("Dense residual and QR norm disagree")
        solutions.append((solution, c, den, dose, align, torch.from_numpy(ideal).float()))
        warm = c
    native = runtime.head(torch.stack([entry[-1] for entry in solutions])).numpy()
    inherited = score(baseline.numpy(), target)
    sample_arrays = {}
    rows = []
    for i, k in enumerate(WIDTHS):
        solution, c, den, dose, align, vec = solutions[i]
        native_row = score(native[i], target)
        scores = (table[:, 0] + np.einsum("ij,j->i", table[:, 1:k+1], c)) / den
        pred = score(scores, target)
        head_err = float(np.abs(scores - native[i]).max())
        native_dose = float((vec.double() - h.double()).norm() / h.double().norm())
        valid = (reset_parity["same_winner"] and reset_parity["max_abs"] <= HEAD_ATOL
                 and pred["winner"] == target == native_row["winner"] and pred["margin"] >= KAPPA
                 and native_row["margin"] >= KAPPA and head_err <= HEAD_ATOL and native_dose <= RADIUS + 1e-6
                 and dose <= RADIUS + 1e-8 and np.abs(c).max() <= BOX+1e-9 and align >= TRUST_MIN-1e-8)
        support = solution.pop("support")
        row = dict(split=split, seed=seed, group=group["group"], assignment=a, query=q, width=k,
                   target=target, vocabulary=len(scores), validated=bool(valid), baseline_D=inherited,
                   status="native_witness" if valid else "unresolved", reset_parity=reset_parity,
                   full_native=native_row, full_projected=pred, max_head_error=head_err,
                   denominator_ratio=den, displacement_ratio=dose, native_dose=native_dose,
                   alignment=align, support_count=len(support), **solution)
        if not np.isclose(solution["projected_margin"], pred["margin"], atol=1e-8, rtol=1e-8):
            raise ArithmeticError("Solver and reconstructed worst rival disagree")
        region = add_region(row, table, factor[:, :k+1], dose_factor[:, :k], signed_alignment[:k], support)
        # Publish the full numerical worst rival for every row. Prefix and region
        # factors are unnecessary duplicates outside train-only region records.
        rival = pred["rival"]
        row["worst_difference"] = (table[target, :k+1] - table[rival, :k+1]).tolist()
        if sample:
            sample_arrays[f"normalized_{k}"] = scores
            sample_arrays[f"native_{k}"] = native[i]
            row["example_file"] = f"cone_example_{seed}.npz"
        rows.append((row, region if valid and split == "train" else None))
    if sample:
        sample_arrays["four_basis_projection"] = table[:, :5]
        sample_arrays["residual_factor"] = factor
        sample_arrays["displacement_factor"] = dose_factor
        sample_arrays["trust"] = signed_alignment
        sample_arrays["baseline_D"] = baseline.numpy()
        with (destination / rows[0][0]["example_file"]).open("xb") as out:
            np.savez_compressed(out, **sample_arrays)
    return rows


def run_oracles(runtime, models, train, dev, dest, deadline):
    import torch
    from qualification21 import FeatureCache
    from reader23 import Reader

    books_ok(train, dev)
    store = getattr(runtime.base, "store", None)
    if store is not None and "output.bias" in store.shapes:
        raise ValueError("The registered formula requires a bias-free native head")
    since = time.monotonic()
    cutoff = min(deadline, since + BUDGET_SECONDS)
    cache = FeatureCache(runtime)
    dest = Path(dest)
    # Training and monitoring contexts share geometry code. Only training produces a region.
    seeds = (201, 202)
    readers = {s: Reader.from_v22(models["D."+str(s)], 32).eval() for s in seeds}
    train_regions, outcomes, reset = {}, Counter(), {}
    status = "complete"
    with torch.no_grad(), (dest/"cone_rows.jsonl").open("x", encoding="utf8", newline="\n") as out, \
            (dest/"cone_regions.jsonl").open("x", encoding="utf8", newline="\n") as region_file:
        try:
            for gi in range(GROUPS):
                # Alternate the first split and seed at every group in case the budget clips the tail.
                books = (("dev", dev), ("train", train))[::1 if gi % 2 == 0 else -1]
                for split, book in books:
                    group = book["groups"][gi]
                    for seed in seeds[::1 if gi % 2 == 0 else -1]:
                        if time.monotonic() >= cutoff:
                            raise TimeoutError("Geometry subbudget expired")
                        model = readers[seed]
                        h, r, z0, B, _, _ = build_group(runtime, model, group, cache)
                        qids = tuple(tuple(q) for q in group["questions"][:2])
                        if qids not in reset:
                            raw = runtime.native(qids)
                            cached = runtime.head(h[:2])
                            reset[qids] = [dict(same_winner=int(x.argmax()) == int(y.argmax()),
                                                max_abs=float((x-y).abs().max())) for x, y in zip(raw, cached)]
                        keys = cache(group["questions"][:2]).key.repeat(2, 1)
                        coeff = model.predict_coefficients(r, keys, h)[:, :4]
                        base_z = models["D."+str(seed)].query_from_read(r, keys, h, z0)
                        baseline = runtime.head(base_z)
                        table = projected(runtime, h, B)
                        for i in range(4):
                            a, q = divmod(i, 2)
                            records = measure(runtime, group, split, seed, a, q, h[i], B[i], table[i],
                                              runtime.base.config.eps, coeff[i], baseline[i], reset[qids][q],
                                              cutoff, split == "dev" and gi == 0 and i == 0, dest)
                            for row, region in records:
                                write_obj(out, row)
                                outcomes[f'{split}/{seed}/{row["width"]}/{row["status"]}'] += 1
                                if region is not None:
                                    write_obj(region_file, region)
                                    train_regions[key(region)] = region
                            out.flush()
                            region_file.flush()
                        del table
        except TimeoutError:
            status = "budget_incomplete"
    summary = dict(status=status, seconds=time.monotonic()-since, budget_seconds=BUDGET_SECONDS,
                   counts=dict(outcomes), groups_per_split=GROUPS, seeds=list(seeds), widths=list(WIDTHS),
                   region_count=len(train_regions), kappa=KAPPA, box=BOX, radius=RADIUS,
                   trust_min=TRUST_MIN, solver_buffer=BUFFER, cut_rounds=CUT_ROUNDS, head_atol=HEAD_ATOL)
    with (dest/"cone_summary.json").open("x", encoding="utf8", newline="\n") as out:
        write_obj(out, summary)
    return train_regions


def recount(directory):
    """Re-evaluate the sparse numerical records and the two archived full-vocabulary examples."""
    directory = Path(directory)
    rows = [json.loads(s) for s in (directory/"cone_rows.jsonl").read_text().splitlines()]
    regions = [json.loads(s) for s in (directory/"cone_regions.jsonl").read_text().splitlines()]
    summary = json.loads((directory/"cone_summary.json").read_bytes())
    counts, expected, seen = Counter(), set(), set()
    sample_count = 0

    def close(a, b, tol=2e-7):
        if not np.allclose(a, b, rtol=0, atol=tol):
            raise ValueError(f"Numerical mismatch: {a} vs {b}")

    for row in rows:
        k = row["width"]
        ident = (row["split"],) + key(row)
        if ident in seen or row["split"] not in ("dev", "train") or k not in WIDTHS:
            raise ValueError("Duplicate or unknown geometry case")
        seen.add(ident)
        c = np.asarray(row["coeff"])
        if c.shape != (k,):
            raise ValueError("Incorrect basis width")
        val = np.r_[1., c] @ np.asarray(row["worst_difference"]) / row["denominator_ratio"]
        close(val, row["full_projected"]["margin"])
        for name in ("full_native", "baseline_D", "full_projected"):
            receipt = row[name]
            close(receipt["target_logit"]-receipt["rival_logit"], receipt["margin"], 3e-5)
        native, projected_ = row["full_native"], row["full_projected"]
        valid = bool(native["winner"] == projected_["winner"] == row["target"] and
                     min(native["margin"], projected_["margin"]) >= 1. and row["alignment"] >= .05-1e-8
                     and row["native_dose"] <= 4.+1e-6 and row["displacement_ratio"] <= 4.+1e-8
                     and np.abs(c).max() <= 8.+1e-9 and row["max_head_error"] <= .001
                     and row["reset_parity"]["same_winner"] and row["reset_parity"]["max_abs"] <= .001)
        if valid != row["validated"] or row["status"] != ("native_witness" if valid else "unresolved"):
            raise ValueError("Incorrect witness classification")
        counts[f'{row["split"]}/{row["seed"]}/{k}/{row["status"]}'] += 1
        if valid and row["split"] == "train":
            expected.add(key(row))
        if "example_file" in row:
            name = f'cone_example_{row["seed"]}.npz'
            if row["example_file"] != name or row["split"] != "dev":
                raise ValueError("Invalid example reference")
            with np.load(directory/name, allow_pickle=False) as example:
                proj = example[f"normalized_{k}"]
                actual = example[f"native_{k}"].astype("d")
                if len(actual) != row["vocabulary"] or proj.shape != actual.shape:
                    raise ValueError("Incomplete vocabulary")
                rival_mask = np.arange(len(actual)) != row["target"]
                for vector, receipt in ((proj, projected_), (actual, native), (example["baseline_D"], row["baseline_D"])):
                    if int(vector.argmax()) != receipt["winner"]:
                        raise ValueError("Recomputed native winner disagrees")
                    close(float(vector[row["target"]]) - float(vector[rival_mask].max()), receipt["margin"], 3e-5)
                close(np.max(np.abs(actual - proj)), row["max_head_error"])
                denominator = np.linalg.norm(example["residual_factor"][:, :k+1] @ np.r_[1., c])
                close(denominator, row["denominator_ratio"])
                close(np.linalg.norm(example["displacement_factor"][:, :k] @ c), row["displacement_ratio"])
                close(1 + example["trust"][:k] @ c, row["alignment"])
                if k == 4:
                    close(example["four_basis_projection"] @ np.r_[1., c] / denominator, proj)
            sample_count += 1
    if len({key(r) for r in regions}) != len(regions) or {key(r) for r in regions} != expected:
        raise ValueError("Training regions differ from verified training witnesses")
    for r in regions:
        if r["split"] != "train" or r["target"] in r["rival_ids"] or len(set(r["rival_ids"])) != len(r["rival_ids"]):
            raise ValueError("Invalid privileged training region")
        c = np.asarray(r["coeff"])
        den = np.linalg.norm(np.asarray(r["residual_factor"]) @ np.r_[1., c])
        if np.min(r["intercepts"] + np.asarray(r["slopes"]) @ c) < den*KAPPA-1e-8:
            raise ValueError("Witness fails a stored region constraint")
    if dict(counts) != summary["counts"] or len(regions) != summary["region_count"]:
        raise ValueError("Summary does not match observations")
    if summary["status"] == "complete" and len(rows) != GROUPS*2*2*4*len(WIDTHS):
        raise ValueError("Incomplete panels")
    return dict(rows=len(rows), certified_train_regions=len(regions), exhaustive_example_checks=sample_count,
                counts=dict(counts), status=summary["status"])


def paired_interval(differences):
    groups = np.asarray(differences, dtype=float)
    if not len(groups):
        return None
    rng = np.random.default_rng(230071)
    means = groups[rng.integers(len(groups), size=(10000, len(groups)))].mean(1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def geometry_report(directory):
    """Join final common monitor predictions to the same crossed geometry questions."""
    directory = Path(directory)
    audit = recount(directory)
    rows = [json.loads(x) for x in (directory/"cone_rows.jsonl").read_text().splitlines()]
    groups = defaultdict(dict)
    for r in rows:
        if r["split"] == "dev":
            ident = (r["group"], r["assignment"], r["query"])
            groups[r["seed"], r["width"]][ident] = r
    path = directory/"milestones.jsonl"
    steps = [r["step"] for r in (json.loads(x) for x in path.read_text().splitlines()) if "monitor" in r] if path.exists() else []
    step = max(steps) if steps else None
    predicted = defaultdict(dict)
    if step is not None:
        with gzip.open(directory/"development.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                if (r["type"] == "trial" and r.get("tag") == f"monitor-step{step}" and r["facts"] == 2
                        and r["delay"] == 0 and r["interference"] == "immediate" and r["split"] == "dev"):
                    ident = (r["group"], r["assignment"], r["query"])
                    if ident in predicted[r["model"]]:
                        raise ValueError("Duplicate monitoring case")
                    predicted[r["model"]][ident] = r
    text = ["# Native normalized-margin geometry", "",
            f'The solver recorded **{audit["status"]}**. The archive contains {audit["rows"]} width-specific observations, '
            f'{audit["certified_train_regions"]} native-validated training regions and '
            f'{audit["exhaustive_example_checks"]} archived full-vocabulary example checks.', "",
            "Each count below uses the matched immediate crossed monitoring queries. Two assignments share each context, "
            "and each assignment asks about both keys. Both seeds share the monitoring contexts. Widths share queries. "
            "A witness must beat every native rival by at least one logit within the registered trust and dose constraints.", "",
            "| Seed | Width | Queries | Frozen D top one | Frozen D margin ≥1 | Witnesses ≥1 | Both witnessed / complete pairs | Unresolved |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (s,k), data in sorted(groups.items()):
        values = list(data.values())
        both = [[data.get((g,a,q)) for q in (0,1)] for g,a in sorted({(g,a) for g,a,q in data})]
        both = [p for p in both if all(p)]
        n = sum(r["validated"] for r in values)
        hits = sum(r["target"] == r["baseline_D"]["winner"] for r in values)
        strong = sum(r["baseline_D"]["margin"] >= 1. for r in values)
        joint = sum(all(r["validated"] for r in pair) for pair in both)
        text.append(f"| {s} | {k} | {len(values)} | {hits} | {strong} | {n} | {joint}/{len(both)} | {len(values)-n} |")
    text += ["", "## Matched controller outcomes", ""]
    if step is None:
        text += ["No complete common monitor checkpoint was available for this comparison."]
    else:
        text += [f"The last complete common monitor was step {step}. The difference column subtracts the controller's "
                 "one-logit rate from the validated witness rate, in percentage points. The pointwise 95% percentile "
                 "interval resamples whole contexts with replacement (10,000 replicates, seed 230071). "
                 "The final two columns retain errors in each direction.", "",
                 "| Seed | Width | Objective | Queries | Native top one | Joint top one / pairs | Native margin ≥1 | Witness − controller, pp [95%] | Witness only ≥1 | Controller only ≥1 |",
                 "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for (s,k), data in sorted(groups.items()):
            for kind in ("plain","region"):
                model = f"w{k}_{kind}.{s}"
                hits = strong = only_w = only_c = 0
                diff = defaultdict(list)
                pairs = defaultdict(list)
                for ident, oracle in data.items():
                    real = predicted[model].get(ident)
                    if real is None or real["target"] != oracle["target"]:
                        raise ValueError(f"Missing or misaligned {model} monitoring prediction")
                    scored = real["scores"]["correct"]
                    qualifies = scored["full_margin"] >= 1.
                    witnessed = oracle["validated"]
                    answered = scored["winner"] == oracle["target"]
                    hits += int(answered)
                    strong += int(qualifies)
                    only_w += int(witnessed and not qualifies)
                    only_c += int(qualifies and not witnessed)
                    diff[ident[0]].append(int(witnessed)-int(qualifies))
                    pairs[ident[:2]].append(answered)
                paired = [p for p in pairs.values() if len(p) == 2]
                contrasts = [np.mean(v) for v in diff.values()]
                lo, hi = paired_interval(contrasts)
                effect = 100*np.mean(contrasts)
                text.append(f"| {s} | {k} | {kind} | {len(data)} | {hits} | {sum(all(p) for p in paired)}/{len(paired)} | "
                            f"{strong} | {effect:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] | {only_w} | {only_c} |")
    text += ["", "A witness-only case establishes that a target-informed choice in this span reached the margin missed "
             "by the deployed controller on that question. Unresolved searches leave reachability open. "
             "Controllers operate over the full physically capped box and may succeed outside the oracle's extra trust halfspace. "
             "These overlapping development groups informed the stopping rule. Sealed qualification estimates transfer separately.",
             "", "[Derivation](MATH.md) · [Geometry observations](results/fit/cone_rows.jsonl) · "
             "[Original native development predictions](results/fit/development.jsonl.gz)"]
    return "\n".join(text)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.replay is not None:
        print(json.dumps(recount(args.replay), indent=2))
    else:
        print(geometry_report(args.report), end="")
