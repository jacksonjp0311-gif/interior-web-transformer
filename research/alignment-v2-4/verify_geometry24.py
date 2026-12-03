"""Independent numerical recount for write-time alignment. No native model access."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(x, y, tolerance=1e-10):
    require(math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=tolerance, abs_tol=tolerance),
            f"Numerical disagreement {x} versus {y}")


def direction(row, y, vocab):
    """Recombine disjoint vocab blocks and the separately logged closest inequality."""
    require(len(row["blocks"]) == (vocab+4095)//4096, "Vocabulary block count")
    larger = tied = earlier = 0
    lows, peaks = [], []
    for b, (low, above, tie, before, maximum, idx) in enumerate(row["blocks"]):
        lo, hi = b*4096, min((b+1)*4096,vocab)
        require(lo <= idx < hi and 0 <= above and 0 <= before <= tie and above+tie <= hi-lo,
                "Invalid vocabulary block")
        if lo <= y < hi:
            require(tie >= 1 and before <= y-lo, "Target is missing from its block")
        elif y >= hi:
            require(before == tie, "Earlier tie count")
        else:
            require(not before, "Later tie count")
        if low is not None:
            require(math.isfinite(low), "Nonfinite angular gap")
            lows.append(low)
        if maximum is not None:
            require(idx != y and math.isfinite(maximum), "Invalid native rival")
            peaks.append((maximum,idx))
        else:
            require(hi-lo == 1 and lo == y, "Unexplained empty native block")
        larger += above
        tied += tie
        earlier += before
    require(row["ties"] == tied-1 and row["rank"] == 1+larger+earlier, "Native rank or ties")
    best, rival = max(peaks, key=lambda t:(t[0],-t[1]))
    require(row["rival"] == rival, "Wrong maximizing native rival")
    equal(row["rival_logit"], best)
    margin = row["target_logit"] - best
    equal(margin, row["native_margin"])
    winner = y if margin > 0 or (margin == 0 and y < rival) else rival
    require(winner == row["winner"] and (winner == y) == (row["rank"] == 1), "Native winner")
    require(0 <= row["norm"] <= 1 and 0 <= row["duplicate_rows"] < vocab, "Norm or duplicate count")
    require(0 <= row["gamma_rival"] < vocab and row["gamma_rival"] != y, "Closest rival index")
    require(0 <= row["max_native_error"] and 0 <= row["uncertainty"] and row["distance_upper"] >= 0,
            "Negative numerical guard")
    if lows:
        require(row["distance_upper"] > 0, "Missing nonzero row difference")
        lower = (row["numerator"] - row["uncertainty"]) / row["distance_upper"]
        equal(lower, min(lows))
        equal(lower, row["blocks"][row["gamma_rival"]//4096][0])
    else:
        require(row["duplicate_rows"] == vocab-1, "No nonduplicate rival")
        lower = 0.
    equal(lower, row["guarded_min"])
    ok = lower > 0 and row["duplicate_rows"] == 0 and margin > 0 and row["max_native_error"] <= .001
    require(ok == row["certified"], "Incorrect strict-winner certificate")
    equal(row["gamma"], lower if ok else 0.)
    require(0 <= row["gamma"] <= row["norm"] + 1e-10, "Radius larger than vector norm")
    return ok


def dual(row, y, vocab, width):
    """Any convex combination bounds the optimum, independent of solver termination."""
    support = row["active_ids"]
    m = len(support)
    require(0 <= row["rounds"] <= 12 and 0 <= row["iterations"] <= 192*row["rounds"],
            "Exceeded registered solver limits")
    require(m <= 12*row["rounds"] and len(set(support)) == m and
            all(0 <= j < vocab and j != y for j in support), "Invalid support set")
    require(len(row["simplex_weights"]) == m and len(row["active_gram"]) == m*(m+1)//2, "Support shape")
    require(0 <= row["upper"] <= 1, "Dual upper bound")
    if m:
        weights = np.asarray(row["simplex_weights"], dtype=float)
        require(np.all(weights > 0) and np.isfinite(weights).all(), "Invalid simplex weights")
        equal(sum(weights), 1.)
        G = np.empty((m,m))
        i,j = np.triu_indices(m)
        G[i,j] = G[j,i] = row["active_gram"]
        require(np.max(np.abs(G)) <= 1+1e-10 and np.all(np.abs(G.diagonal()-1) <= 1e-10),
                "Invalid cosines")
        squared = float(np.sum(weights[:,None]*weights*G))
        guard = 32 * np.finfo(float).eps * width
        equal(max(row["upper"] - guard, 0.)**2, squared, 2e-9)
    else:
        equal(row["upper"], 1.)
    gap = row["upper"]-row["gamma"]
    equal(gap, row["gap"])
    require(gap >= -1e-10, "Inconsistent primal and dual bounds")
    converged = row["certified"] and 0 <= gap <= .0001
    status = ("duplicate_row" if row["duplicate_rows"] else
              "verified_optimum_tolerance" if converged else
              "verified_lower_only" if row["certified"] else "unresolved")
    require(row["converged"] == converged and row["status"] == status, "Incorrect convergence status")


def verify_record(record):
    y, vocab, width = (record[k] for k in ("token","vocabulary","width"))
    require(vocab >= 2 and 0 <= y < vocab and width > 0, "Invalid observed token")
    if "chunk" in record:
        require(record["chunk"][record.get("position",-1)] == y, "Observed token does not match incoming chunk")
    for name in ("B","C"):
        direction(record[name], y, vocab)
    require(record["B"]["duplicate_rows"] == record["C"]["duplicate_rows"], "Inconsistent duplicate check")
    dual(record["C"], y, vocab, width)
    require(0 <= record["batch_index"] < record["batch"] <= 32, "Invalid STORE batch")
    times = [record[k] for k in ("B_seconds", "solver_seconds", "verify_seconds")]
    require(min(times) >= 0, "Invalid elapsed seconds")
    equal(sum(times), record["seconds"])


def replay(path):
    if path.is_dir():
        choices = [q for q in (path/"geometry.jsonl",path/"geometry.jsonl.gz") if q.exists()]
        require(len(choices) == 1, "Expected one geometry archive")
        path = choices[0]
    events, seen = defaultdict(list), set()
    with (gzip.open if path.suffix == ".gz" else open)(path,"rt",encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            verify_record(row)
            split = row.get("split","fixture")
            key = split, row.get("index",len(events[split]))
            require(key not in seen, "Duplicate observed chunk index")
            seen.add(key)
            events[split].append(row)
    require(seen, "Empty geometry archive")
    by_split = {}
    for split, rows in sorted(events.items()):
        totals = {"events":len(rows), "distinct_values":len({r["token"] for r in rows})}
        for k in ("B_seconds","solver_seconds","verify_seconds","seconds"):
            totals[k] = math.fsum(r[k] for r in rows)
        for name in ("B","C"):
            data = [r[name] for r in rows]
            totals[name] = dict(certified=sum(r["certified"] for r in data),
                                strict_native_wins=sum(r["native_margin"] > 0 for r in data),
                                tied_at_target=sum(r["ties"] > 0 for r in data),
                                duplicate_targets=sum(r["duplicate_rows"] > 0 for r in data),
                                gamma_min_median_max=np.quantile([r["gamma"] for r in data],[0,.5,1]).tolist(),
                                margin_min_median_max=np.quantile([r["native_margin"] for r in data],[0,.5,1]).tolist(),
                                max_native_error=max(r["max_native_error"] for r in data))
        totals["C"]["status"] = dict(Counter(r["C"]["status"] for r in rows))
        totals["C"]["gap_min_median_max"] = np.quantile([r["C"]["gap"] for r in rows],[0,.5,1]).tolist()
        by_split[split] = totals
    with path.open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    return {"status":"reproduced","archive_sha256":sha,"observations":len(seen),"splits":by_split,
            "scope":"Per-block rank, ties, strongest rival, guarded distance, active Gram and simplex checks. Recomputing the block scores and cosines from frozen head rows requires local native assets."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out","--output",type=Path)
    args=parser.parse_args()
    result=replay(args.archive)
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
    print(json.dumps(result,allow_nan=False))
