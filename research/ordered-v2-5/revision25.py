"""Independent descriptive localization of the registered replacement test."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def paired(a):
    # Average seeds inside each twin, then resample independently in each panel.
    x = np.array([[[a[s,i,k] for k in (201,202)] for i in range(8)]
                  for s in ("extraA","extraB")],dtype=float).mean(-1)
    rng = np.random.default_rng(210901)
    dist = np.stack([row[rng.integers(8,size=(10000,8))].mean(1) for row in x]).mean(0)
    lo,hi = np.percentile(dist,[2.5,97.5])
    return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def render(pkg):
    root = pkg/"results/seal"
    book = {s:json.loads((pkg/"panels"/(s+".json")).read_bytes()) for s in ("extraA","extraB")}
    rows = [json.loads(line) for line in (root/"challenge.jsonl").read_text().splitlines()]
    decisions = {}
    ranking = {}
    result = defaultdict(Counter)
    geometry = defaultdict(list)
    for row in rows:
        s,i,k,q,t = [row[key] for key in ("split","group","seed","q","task")]
        g = book[s]["groups"][i]
        if q==0:
            geometry[t].append(row["geometry"])
        if t!="revision":
            continue
        original,replacement = g["values"]
        assert row["target"]==replacement and original!=replacement
        ids = (s,i,k)
        value = row["generated"]
        raw = [a["raw"] for a in row["steps"]]
        c = result[q]
        c.update(n=1,exact=int(value==replacement),raw=int(raw==replacement),
                 old=int(value==original),other=int(value not in (original,replacement)),
                 short_long=int(len(value)!=len(replacement)),
                 inactive=int(any(not st["active"] for st in row["steps"])))
        if q==0:
            assert ids not in decisions
            decisions[ids] = int(value==replacement)
            ranking[ids] = int(raw==replacement)
    assert len(rows)==576 and len(decisions)==32 and result[1]["n"]==32
    lines = ["# When an association changes","",
             "This supplementary recount separates the replaced key from the other key in the registered challenge. The original pair is K₀ → A and K₁ → B. A new write assigns K₀ → B. Both keys now have the same target. Each twin is measured under two fitted seeds. There are 16 independent extra groups, eight per panel.","",
             "| Query | N | Correct | Returned A | Other answer | Raw correct | Wrong length | Any inactive read |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,label in enumerate(("Changed key","Unchanged key")):
        lines.append("| "+label+" | "+" | ".join(str(result[i][key]) for key in
                     ("n","exact","old","other","raw","short_long","inactive"))+" |")
    lines += ["",f"On the changed key the full native rate was **{paired(decisions)}**. The raw head applied to the retrieved vectors along the actual generation path gave {paired(ranking)}. The paired difference, final minus raw, was {paired({i:v-ranking[i] for i,v in decisions.items()})}. These descriptive pointwise 95% intervals resample twins independently within each panel with 10,000 PCG64 draws, seed 210901. Neither the raw head nor this post-run breakdown determined eligibility.","",
              "## Why equal-weight ridge cannot encode recency","",
              "Let U contain the written unit addresses and V the corresponding targets, including the end coordinate. In exact arithmetic, equal-confidence ridge with the registered regularizer gives",
              "",r"$$S=VU^T(0.25 I+UU^T)^{-1}.$$","",
              "Two writes at the same address u add the same terms in either order. Their contribution to the numerator is "+r"$(v_A+v_B)u^T$"+", and to the Gram matrix it is "+r"$2uu^T$"+". Consequently even a perfect reader of this state cannot satisfy last-write-wins on both orders of the same conflicting history. This is a property of the ideal recurrence. Roundoff and other simultaneous associations can affect individual outputs. The trials measured one replacement order, without a matched reverse-order intervention.","",
              "The restoration control then writes A again at K₀. The original now has two votes against one and is also the latest value. Success on this control cannot distinguish majority evidence from recency. The observed raw misses precede the residual blend. This does not attribute every final error to a single stage.","",
              "## Association load","",
              "One row per bank contributes geometry, regardless of query count. Effective rank uses the participation ratio. Collisions count pairs of ordinal addresses with absolute cosine at least 0.9. The largest load tests only the original two answers amid 30 additional writes. It does not query all 32 associations.","",
              "| Task | Banks | Mean ordinal writes | Mean rank | Mean effective rank | Collisions | Near-identical pairs |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for t in ["capacity"+str(n) for n in (1,2,4,8,16,32)]+["relations","revision","contradiction"]:
        data = geometry[t]
        avg = [f"{np.mean([z[key] for z in data]):.3f}" for key in ("count","rank","effective_rank")]
        counts = [str(sum(z[key] for z in data)) for key in ("collisions","exact_collisions")]
        lines.append("| "+" | ".join([t,str(len(data)),*avg,*counts])+" |")
    lines += ["","[Raw extension rows](results/seal/challenge.jsonl) · [Separate panel decisions](QUALIFICATION.md) · [Proof and packed state](MATH.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    with Path(sys.argv[1]).open("x",encoding="utf8",newline="\n") as out:
        out.write(render(Path(__file__).resolve().parent))
