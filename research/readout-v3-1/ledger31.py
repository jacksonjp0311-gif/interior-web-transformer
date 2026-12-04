"""Render the human-readable gate ledger from the portable decision archive."""
import argparse
import json
from paths31 import HERE


def mark(flag):
    return "PASS" if flag else "FAIL"


def rate(x):
    return f"{x['hits']}/{x['n']}"


def interval(x):
    a,b=x["ci95"]
    return f"{x['mean']:.3f} [{a:.3f}, {b:.3f}]"


def render(decision):
    q=decision["qualification"]
    out=["# v3.1.0 · Qualification ledger", "",
         f"**{decision['decision']}** · Historical and geometric checks {mark(decision['diagnostics_pass'])}. "
         f"Complete B_gate {mark(q['v26']['pass'])}. Complete v3.0 {mark(q['v30']['pass'])}. "
         "The checkpoint closes here for human review.", "",
         "[Frozen thresholds](PREREGISTRATION.md) · [All endpoints, intervals and gates](results/decision.json) · [Study results](RESULTS.md)", "",
         "Each row below uses 12 independent base contexts or 32 prompts, conditional on the donor schedule. "
         "Seeds repeat the same examples. Differences are paired. Brackets show pointwise 95% percentile intervals. "
         "Only positive targets enter native counts. The control column groups swapped, disabled and reset hits in that order. "
         "The empty output matched disabled. A signed end or the four-token cap is required. No pooling can rescue a failed cell.","",
         "| Reader | Panel/seed | Roles | Revision | Capacity | Repair suite | Automatic | Forced | Recomputed | Overall |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ("v26","v30"):
        for k,c in q[arm]["panels"].items():
            flags=[c["roles"]["pass"],c["revision_pass"],c["capacity_pass"],c["stress_pass"],
                   c["language_pass"],c["forced_pass"]]
            extra=mark(c["calibrated_pass"]) if arm=="v26" else "diagnostic"
            out.append(f"| {arm} | {k} | "+" | ".join(map(mark,flags))+f" | {extra} | {mark(c['pass'])} |")
    for k,pair in q["paired"].items():
        out.extend(["",f"## Panel and seed {k}", "",
                    "The paired column gives B_gate minus v3.0 exact accuracy, in proportions. "
                    "The same contrast appears once per task. Failed checks retain the original scorer names. "
                    "A dash means no latest target on this task.","",
                    "| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |",
                    "|---|---|---|---|---|---|---|---|---|"])
        for name in q["v26"]["panels"][k]["tasks"]:
            for arm in ("v26","v30"):
                x=q[arm]["panels"][k]["tasks"][name]
                fail=", ".join(n for n,ok in x["checks"].items() if not ok) or "none"
                a=x["all"]
                diff=interval(pair["tasks"][name]["all"]) if arm=="v26" else ""
                latest=rate(x["latest"]["active"]) if "latest" in x else "—"
                controls=f"{a['swapped']['hits']} / {a['zero']['hits']} / {a['zero']['hits']}"
                out.append(f"| {name} | {arm} | {rate(a['active'])} | {latest} | {rate(x['unchanged']['active'])} | "
                           f"{rate(x['joint']['active'])} | {controls} | {diff} | {fail} |")
        out.extend(["","### Load and interference","",
                    "One nested competitor pool per panel. Both assignments query every slot. "
                    "The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.","",
                    "| Slots | B_gate | v3.0 | Occupied in both assignments |","|---|---|---|---|"])
        for n in sorted(q["v26"]["panels"][k]["capacity"],key=int):
            occ=pair["occupancy"]["load"+n]
            cols=[]
            for arm in ("v26","v30"):
                c=q[arm]["panels"][k]["capacity"][n]
                cols.append(rate(c["active"])+" "+mark(c["pass"]))
            out.append(f"| {n} | {cols[0]} | {cols[1]} | {occ['0']}, {occ['1']} |")
        out.extend(["","| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |",
                    "|---|---|---|---|---|---|---|---|"])
        for arm in ("v26","v30"):
            x=q[arm]["panels"][k]["tasks"]["delay32"]
            stress=q[arm]["stress"]["panels"][k]
            values=[rate(stress[n]) for n in ("rejected","recovered","unrelated","ambiguous","irrelevant","wrong_relation")]
            out.append(f"| {arm} | {interval(x['retention'])} | "+" | ".join(values)+" |")
        out.extend(["","### Ordinary language","",
                    "Excess next-token loss in nats relative to the same unassisted prompt. "
                    "The 0.25 threshold applies to the upper endpoint.","",
                    "| Reader | Fresh | Carried | Forced | Recomputed |","|---|---|---|---|---|"])
        for arm in ("v26","v30"):
            lang=q[arm]["panels"][k]["language"]
            out.append(f"| {arm} | "+" | ".join(interval(lang[n]) for n in
                                               ("fresh","full","forced","calibrated_loss"))+" |")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    text=render(json.loads((HERE/"results/decision.json").read_bytes()))
    dest=HERE/"QUALIFICATION.md"
    if args.check:
        if dest.read_text(encoding="utf8")!=text:
            raise ValueError("Decision ledger changed")
        print("Decision ledger verified")
    else:
        dest.write_text(text,encoding="utf8",newline="\n")
