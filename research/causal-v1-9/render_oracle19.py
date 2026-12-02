"""Independently recount archived post-normalization oracle certificates; no Qwen dependency."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def check(test, detail):
    if not test:
        raise ValueError(detail)


def close(actual, expected, label, *, atol=2e-8, rtol=2e-9):
    check(math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol), label)


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |",
                     "|" + "|".join(["---"] * len(columns)) + "|",
                     *["| " + " | ".join(str(s) for s in row) + " |" for row in rows]])


def load_cases(folder):
    raw = (folder / "oracle.json").read_bytes()
    receipts = json.loads(raw)
    obs_path = folder / "oracle_observations.jsonl"
    observations = [json.loads(b) for b in obs_path.read_bytes().splitlines()]
    key = lambda c: (c["group"], c["assignment"])
    ids = sorted(set(map(key, receipts)))
    check(len(receipts) == len(ids) == 4 and len({g for g, _ in ids}) == 2,
          "Expected four observations across two development groups")
    check({a for _, a in ids} == {0, 1}, "Expected both role assignments")
    obs = {(r["group"], r["assignment"], r["arm"]): r for r in observations}
    check(len(obs) == len(observations) == 12 and
          all((*k, a) in obs for k in ids for a in ("intact", "reset", "packet")), "Unmatched observations")
    for r in receipts:
        check(r["kappa"] == 1 and 0 <= r["target"] != r["foil"], "Frozen positive margin or IDs")
        if "certificate" in r:
            cert = r["certificate"]
            witness = cert["witness"]
            tokens = witness["rivals"]
            n = len(tokens)
            check(r["target"] not in tokens and len(set(tokens)) == n, "Duplicate or invalid active token")
            alpha = np.asarray(witness["alpha"], dtype=float)
            rhs = np.asarray(witness["rhs"], dtype=float)
            gram = np.asarray(witness["gram"], dtype=float).reshape(n, n)
            check(alpha.shape == rhs.shape == (n,) and np.isfinite(rhs).all() and
                  np.isfinite(gram).all() and np.isfinite(alpha).all() and np.all(alpha >= 0), "Bad witness")
            if n:
                check(np.max(np.abs(gram - gram.T)) < 1e-8 and np.linalg.eigvalsh(gram)[0] > -1e-7,
                      "Invalid active Gram matrix")
            primal = 0.5 * float(alpha @ gram @ alpha)
            dual = float(alpha @ rhs) - primal
            lower = max(0.0, dual)
            close(primal, cert["primal_half_norm_sq"], "Primal")
            close(dual, cert["dual_half_objective"], "Dual")
            close(primal - lower, cert["gap"], "Gap")
            close(math.sqrt(2 * primal), cert["norm"], "Upper norm")
            close(math.sqrt(2 * lower), cert["lower_norm"], "Lower norm")
            for name, v in r["geometry"].items():
                check(name in ("intact", "packet") and v["norm"] >= 0, "Unexpected displacement")
                if cert["norm"] > 0:
                    close(v["norm_ratio"], v["norm"] / cert["norm"], "Distance ratio")
                    if v["norm"] > 0:
                        check(abs(v["cosine"]) <= 1.00000001, "Invalid cosine")
                        close(v["along_oracle"], v["norm"] * v["cosine"], "Signed projection")
            if r["status"] == "CERTIFIED":
                check(r["max_violation"] <= 0 and r["oracle_rank_float64"] == 1 and
                      -1e-9 <= primal - lower <= 1e-6 + 2e-4 * max(1.0, primal) and
                      r["native"]["oracle"]["rank"] == 1 and r["native"]["oracle"]["winner"] == r["target"] and
                      r["native"]["oracle"]["lead"] >= 1-1e-3, "Oracle gate")
                if n:
                    check((gram @ alpha - rhs).min() >= -1e-7,
                          "Active feasible point inconsistent with full scan")
        for name in ("reset", "intact", "packet"):
            o = obs[(*key(r), name)]
            check(o["y"] == r["target"] and o["foil"] == r["foil"], "Mismatched target labels")
            scores = dict(zip(o["candidates"], o["scores"], strict=True))
            check(len(scores) == 32 and o["winner32"] == max(scores, key=scores.get), "Candidate ranking")
            close(scores[r["target"]] - scores[r["foil"]], o["margin"], "Raw foil margin", atol=5e-6)
            measured = r["native"].get(name)
            if measured:
                check(o["winner"] == measured["winner"] and
                      measured["rank"] >= 1 + sum(v > scores[r["target"]] for v in scores.values()),
                      "Native winner or candidate rank inconsistency")
                close(o["margin"], measured["foil_margin"], "Full-forward/head agreement", atol=2e-3)
        if r["status"] == "CERTIFIED":
            check(set(r["max_capture_logit_error"]) == {"reset", "intact", "packet"} and
                  max(r["max_capture_logit_error"].values()) <= 1e-3, "Missing native head validation")
    return sorted(receipts, key=key), obs, hashlib.sha256(raw).hexdigest()


def render(folder):
    cases, obs, digest = load_cases(folder)
    case_id = lambda r: f"{r['group']} / {r['assignment']}"
    good = [r for r in cases if r["status"] == "CERTIFIED"]
    winners = {name: sum(int(v["winner"] == v["y"]) for v in obs.values() if v["arm"] == name)
               for name in ["intact","reset","packet"]}
    sections = ["# Post-normalization oracle on four development cases",
        f"The target-labeled minimum-norm diagnostic certified {len(good)}/4 cases at the fixed one-logit margin over the full vocabulary. On these same four cases the ordinary intact forward placed the correct token first {winners['intact']}/4 times, the genuine query reset {winners['reset']}/4 and the ordinary historical packet path {winners['packet']}/4. The four cases are two groups with two reciprocal values each. These measurements characterize the output geometry on selected development inputs. [Mathematical derivation](MATH.md) · [Observed predictions](diagnostic/oracle_observations.jsonl)",
        "## Optimality bounds and native ranks",
        "The interval encloses the minimum Euclidean displacement at the final normalized residual, in head-input units, for each certified case. Rank is one-based over Qwen’s vocabulary. A positive lead means the target outranked its strongest competitor. The oracle supplied the true target and ran the exact native affine head after normalization."]
    rows = []
    for r in cases:
        c = r.get("certificate", {})
        bracket = (f"[{c['lower_norm']:.9f}, {c['norm']:.9f}]" if r in good else "—")
        arms = [r.get("native",{}).get(n,{}) for n in ("reset","intact","packet","oracle")]
        rows.append([case_id(r),r["target"],r["status"],bracket,
                     *[f"{a['rank']:,} / {a['lead']:+.4f}" if a else "—" for a in arms]])
    sections.append(table(["Group / assignment","Token","Solver","Minimum norm [lower, upper]",
                           "Reset rank / lead","Intact rank / lead","Packet rank / lead","Oracle rank / lead"],rows))
    sections += ["## Natural and packet movement",
                 "Both displacements start from the same untouched Qwen reset vector. The packet displacement therefore includes the graft’s ordinary contribution as well as the effect of carrying this bank. Isolating the stored fact would require a matched graft-forward donor or zero-bank contrast. Cosine is computed against the target-specific oracle displacement. Signed projection has the same units as the norm."]
    rows = []
    for r in cases:
        witness=r.get("certificate",{}).get("witness",{})
        norm=r.get("certificate",{}).get("norm",0)
        necessary=(sum(a*b for a,b in zip(witness["alpha"],witness["rhs"],strict=True))/norm
                   if norm and r["status"]=="CERTIFIED" else None)
        for label in ("intact","packet"):
            v = r.get("geometry",{}).get(label,{})
            fraction=v["along_oracle"]/necessary if necessary and necessary>0 else None
            rows.append([case_id(r),label,*[fmt(v.get(k),5) for k in ("norm","norm_ratio","cosine","along_oracle")],fmt(fraction,5)])
    sections.append(table(["Group / assignment","Displacement","Norm","Norm / oracle norm",
                          "Cosine with oracle","Signed projection","Projection / necessary threshold"],rows))
    sections.append(r"For any displacement $w$ achieving the registered one-logit lead, every cut satisfies $a_j^Tw\ge d_j$. Multiplying by the nonnegative witness and summing gives a necessary signed projection $w^Tv/\|v\|\ge \alpha^Td/\|v\|$, where $v=A^T\alpha$. The final column compares the measured projection with that threshold. A fraction above one satisfies this weighted constraint alone. Individual rival constraints may still fail.")
    sections += ["## Certificate replay and costs",
                 "An independent NumPy calculation used each published nonnegative dual vector, active Gram matrix and original constraint offsets to recover the primal objective, dual lower bound and norm interval. The all-vocabulary maximum violation and full ranks are receipts from the frozen-head scans. The public candidate scores independently check the foil margin and a lower bound on full rank. Full-rank and feasibility reconstruction against unlisted rivals requires the pinned head and the original reset vector. [Sparse witnesses](diagnostic/oracle.json)"]
    cert_rows = []
    for r in cases:
        c = r.get("certificate",{})
        cert_rows.append([case_id(r),len(c.get("witness",{}).get("alpha",[])),r.get("num_cuts",0),
                          r.get("cutting_rounds",0),f"{c.get('gap',0):.4g}" if c else "—",
                          f"{r['max_violation']:.3g}" if "max_violation" in r else "—",
                          f"{max(r['max_capture_logit_error'].values()):.3g}" if r["max_capture_logit_error"] else "—"])
    sections.append(table(["Group / assignment","Positive dual entries","Cuts","Cutting rounds","Objective gap",
                           "Largest constraint violation","Largest capture/head difference"],cert_rows))
    shared=cases[0]["shared_batch_cost"]
    check(all(r["shared_batch_cost"]==shared for r in cases), "Shared batch resources")
    sections.append(f"All four cases shared {shared['full_vocabulary_sweeps']} full-vocabulary head scans for {shared['head_vectors']} vector evaluations. The fp32 head cache used {shared['head_weight_bytes']:,} bytes and took {shared['head_cache_load_seconds']:.3f} seconds to fill. The oracle batch took another {shared['batch_seconds']:.3f} seconds. Shared expenses are counted once. The numerical receipt has SHA-256 `{digest}`. Every oracle intervention remained outside the native packet evaluation.")
    return "\n\n".join(sections)+"\n"


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=render(args.archive)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        f.write(result)
