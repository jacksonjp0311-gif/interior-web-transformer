"""Descriptive tables computed from the sealed raw records and portable recount."""
import json
from pathlib import Path
from audit26 import estimate, lines, require

HERE = Path(__file__).resolve().parent
D = HERE / "results" / "seal"


def ci(s, scale=100, digits=1):
    fmt = lambda x: f"{x*scale:.{digits}f}"
    return fmt(s["mean"])+" ["+", ".join(map(fmt, s["ci95"]))+"]"


def ledger():
    report = json.loads((D.parent / "recount.json").read_bytes())
    panels = json.loads((D / "decision.json").read_bytes())["panels"]
    extra = report["supplemental"]
    rows = lines(D / "predictions.jsonl.gz")
    lang = lines(D / "language.jsonl")
    tx = {(r["split"],r["seed"],r["group"],r["task"],r["a"]):r for r in lines(D / "transactions.jsonl")}
    out = ["# Decision ledger · v2.6.0", "",
           "Overall **"+report["decision"]+"**. Each row below uses its own panel and frozen seed. "
           "The intervals are pointwise, clustered by context or language prompt. "
           "The same contexts appear under both seeds. [Full decision](results/seal/decision.json) · "
           "[Independent recount](results/recount.json) · [Preregistration](PREREGISTRATION.md)", "",
           "| Panel / seed | STORE | Query | Revision | Capacity | Active language | Grammar | Composition |",
           "|---|---:|---:|---|---|---|---|---|"]
    def verdict(flag):
        return "PASS" if flag else "FAIL"
    def ratio(cell):
        return str(cell["hits"])+"/"+str(cell["n"])
    for k, x in panels.items():
        c = extra["challenge"]["extra"+k]
        pieces = [k, ratio(x["roles"]["store"]), ratio(x["roles"]["query"]), verdict(x["pass"]),
                  verdict(x["capacity_pass"]), verdict(x["forced_pass"])]
        pieces.extend(verdict(t["pass"])+" "+str(t["exact"])+"/"+str(t["n"]) for t in c.values())
        out.append("| "+" | ".join(pieces)+" |")
    out.extend(["", "## Matched end-to-end recall", "",
                "Latest and unchanged are exact sequence counts. Joint requires every present answer in a bank. "
                "Gains are percentage points with 95% intervals against the comparison in the header. "
                "Frozen gains here use the latest question. Donor and disabled gains use all positive questions. "
                "See the machine-readable decision for target lengths, signed stops, raw winners, separate latest "
                "dependence, retention, role and absence checks.", ""])
    for k, x in panels.items():
        out.extend(["### "+k, "", "| Task | Latest | Unchanged | Joint | vs frozen | vs donor | vs disabled | Gate |",
                    "|---|---:|---:|---:|---|---|---|---|"])
        for task,t in x["tasks"].items():
            pieces = [task, ratio(t["latest"]["active"]) if "latest" in t else "–", ratio(t["unchanged"]["active"]),
                      ratio(t["joint"]["active"]), ci(t["latest"]["vs_frozen"]) if "latest" in t else "–",
                      ci(t["all"]["vs_swapped"]), ci(t["all"]["vs_zero"]), verdict(t["pass"])]
            out.append("| "+" | ".join(pieces)+" |")
        out.append("")
    out.extend(["## Order alone", "", "Identical multiset, unrelated value held fixed. Both orders must be right "
                "for an order pair. Latest gain in percentage points.", "",
                "| Panel / seed | Active latest | Frozen latest | Active pairs | Frozen pairs | Paired gain |",
                "|---|---:|---:|---:|---:|---|"])
    for k,v in extra["order"].items():
        show = lambda x: str(x["exact"])+"/"+str(x["n"])
        parts = [k]+[show(v[f][m]) for f in ("latest","both_orders") for m in ("active","frozen")]
        out.append("| "+" | ".join(parts+[ci(v["latest_gain_vs_frozen"])])+" |")
    out.extend(["", "## Ordinary next-token loss", "", "Excess target NLL in nats. The last column is a "
                "post-run paired diagnostic of the forced stress difference. It has no role in the gates.", "",
                "| Panel / seed | Normal routes | Carried | Forced | Forced frozen | Active minus frozen, forced |",
                "|---|---:|---|---|---|---|"])
    for k,x in panels.items():
        a, b = (x["language"][arm] for arm in ("active","frozen"))
        pairs = {(r["index"],r["arm"]):r for r in lang if r["split"]+"/"+str(r["seed"])==k}
        delta = estimate([pairs[i,"active"]["forced"]-pairs[i,"frozen"]["forced"] for i in range(32)])
        vals = [ci(item,1,2) for item in (a["full"],a["forced"],b["forced"],delta)]
        out.append("| "+" | ".join([k,str(a["routed"])]+vals)+" |")
    out.extend(["", "## Positive primary misses", "",
                "Each row lists the attempted write statuses in order. Targets and predictions are token IDs. "
                "These are the non-load misses, with all load misses retained in the raw file.", "",
                "| Panel / seed | Group / assignment / question | Task | Expected | Emitted | Writes |",
                "|---|---|---|---|---|---|"])
    for r in rows:
        if r["task"].startswith("load") or not r["target"] or r["active"] == r["target"]:
            continue
        k = tuple(r[f] for f in ("split","seed","group","task","a"))
        states = " ".join(w[0] for w in tx[k]["writes"])
        pieces = [r["split"]+"/"+str(r["seed"]), "/".join(str(r[f]) for f in ("group","a","q")),
                  r["task"], str(r["target"]), str(r["active"]), states]
        out.append("| "+" | ".join(pieces)+" |")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    import sys
    path = HERE / "QUALIFICATION.md"
    if sys.argv[1:] == ["--write"]:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(ledger())
    else:
        require(path.read_text(encoding="utf8") == ledger(), "Changed qualification tables")
        print("Qualification tables match")
