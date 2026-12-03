"""Produce summary tables from independently recounted, closed evidence."""
from collections import Counter
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def table(lines,header,rows):
    lines.append("| "+" | ".join(header.split("/"))+" |")
    lines.append("|"+"---|"*len(header.split("/")))
    for row in rows:
        assert len(row)==len(header.split("/"))
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def interval(x):
    return "—" if x is None else f"{x['mean']:.4f} [{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]"


def render(r):
    p = read(r/"primary.json")
    role = read(r/"roles_seal.json")
    c = read(r/"controls.json")
    sel = p["selected"]
    assert p["passes"]==read(r/"seal/summary.json")["passes"] and p["native_rows"]==27648
    lines = ["# Qualification ledger","",
             f"**Release {c['release']}.** The published choice was {sel}. The structural gate passed {sum(role['structural'].values())}/4 panel–seed comparisons. The selected family passed all sequence and preservation gates in {sum(v for k,v in p['passes'].items() if k.endswith('/'+sel))}/4. [Registration](PREREGISTRATION.md) · [Independent native recount](results/primary.json) · [Role recount](results/roles_seal.json) · [Controls](results/controls.json)","",
             "Each panel holds 12 twin groups. Both seeds and every variant reuse the groups. An exact hit includes length. The 32 competing chunks have other keys. Delay counts chunks presented. Both selectors rejected the same competitor in panel B, leaving 31 commits there at the longest delay and 32 in A. A four-token answer can end at the cap even without a positive end signal. Historical v2.4 and reset have no stop channel and always generate four tokens. For those systems complete prefix agreement is a more informative measure of content than exact length. All counts below use actual free-running outputs.","",
             "## Role selection","",
             "The structural gate requires 95% exact on each set of unique inputs. Rejections count as misses. The same role predictions feed both address families. Key, relation and span matches below count all inputs, including rejections in the denominator.",""]
    rows = []
    for k,x in role["results"].items():
        for kind,y in x["unique"].items():
            rows.append([k,kind,y["n"],y["exact"],y["rejected"],y["key"],y["relation"],y.get("span","—"),f"{y['accuracy']:.2%}"])
    table(lines,"Panel · seed/Role/N/Exact/Rejected/Key/Relation/Span/Accuracy",rows)
    lines += ["## Registered gates","",
              "Entries give passing cells out of all applicable cells. Exact, dependence, joint and retention preserve the individual formats. The length tests pool formats within a twin. Language is the pointwise paired 95% interval for excess target NLL in nats on 32 carried prompts. The zero comparison must also pass. Every arm is measured even if the selected one fails.",""]
    rows = []
    for k,x in p["arms"].items():
        parts = []
        for flag in ["accuracy_pass","bank_pass","joint_pass","retention_pass"]:
            relevant = [y for y in x["cells"].values() if not (flag=="joint_pass" and y["joint"] is None)
                        and not (flag=="retention_pass" and y["retention"] is None)]
            parts.append(f"{sum(y[flag] for y in relevant)}/{len(relevant)}")
        rows.append([k,*parts,f"{sum(y['pass'] for y in x['lengths'].values())}/32",
                     interval(x["language"]["carried"]),"Pass" if x["language"]["pass"] else "Fail",
                     "Pass" if x["pass"] else "Fail"])
    table(lines,"Panel · seed · arm/Accuracy/Banks/Joint/Retention/Length/Carried NLL/Language/All",rows)
    lines += ["## Free generation","",
              "Each arm has 2,304 sequences per panel and seed. The joint denominator is 768 two-key assignments. Prefix tests all intended positions and ignores trailing words. Token hits use the intended token count as denominator, so missing positions are misses. Raw uses the native head on the addressed vector, even if confidence suppressed the blend. A zero raw vector is uninformative. The [diagnostic report](DIAGNOSTICS.md) separates missing or inactive reads from content and boundary errors.",""]
    rows = []
    for k,x in p["arms"].items():
        b=x["counts"]
        rows.append([k,*[b[f] for f in ("hits","swapped_hits","zero_hits","joint_hits","prefix_hits","swapped_prefix_hits",
                                       "zero_prefix_hits","native_tokens","raw_tokens","target_tokens","premature","overrun","unwanted_repeat")]])
    table(lines,"Panel · seed · arm/Exact/Swap/Zero/Joint/Prefix/Swap prefix/Zero prefix/Native/Raw/Tokens/Early/Long/Unwanted repeat",rows)
    lines += ["## Matched history and absence","",
              "Only the matched history subset enters this comparison. Immediate includes four groups per panel, one at each length. Delay 32 includes one group per panel. Replay checks that a ring with the same byte allocation as the new bank holds the entire short history. Identical prefixes share one native computation. The two history rows are not independent replications. See the [matched differences](results/controls.json) for within-panel paired intervals. No interval is assigned to a single delayed group.",""]
    totals = {}
    for key,stat in c["matched"]["counts"].items():
        split,delay,method = key.split("/",2)
        totals.setdefault((int(delay),method),Counter()).update(stat)
    table(lines,"Delay/Method/N/Exact/Prefix/First/Correct tokens/Intended tokens/Joint/Assignments",
          [[d,k,*[z[i] for i in ("n","exact","prefix","first","tokens","target_tokens","joint_exact","assignments")]]
           for (d,k),z in sorted(totals.items())])
    lines += ["On absent keys the main system can decline to route memory while ordinary Qwen still produces text. A changed continuation is measured against the same zero-state question. Historical v2.4 has no binary presence decision.",""]
    table(lines,"Panel · seed · arm · delay/N/Any activation/First activation/Changed first/Changed sequence",
          [[k,x["n"],x.get("activated","—"),x.get("activated_first","—"),x["different_first"],x["different"]]
           for k,x in sorted(c["absent"].items())])
    ch = c["challenge"]
    lines += ["## Conditional qualification","",f"Challenge status **{ch['status']}**. The worker recorded {ch['rows']} rows. Only full primary and structural eligibility opens these separate contexts.",""]
    if ch["rows"]:
        table(lines,"Panel · seed · task/N/Exact or no activation/Pass",
              [[k,x["n"],x["n"]-x["activated"] if k.endswith("/absent") else x["exact"],ch["passes"][k]]
               for k,x in sorted(ch["counts"].items())])
    lines += ["## All selected-family intervals","",
              "Columns report the point estimate and paired 95% percentile interval over 12 twin groups. A point interval indicates identical observed group outcomes and cannot imply population certainty. Variant order is binary key location, value location, wording, with wording changing fastest. The two-key endpoint is joint assignment accuracy. Retention subtracts 0.8 times the same twin's immediate result. [All arms and lengths](results/primary.json)",""]
    for k,arm in p["arms"].items():
        if not k.endswith("/"+sel):
            continue
        lines += [f"### {k}",""]
        table(lines,"Facts · delay · variant/Exact/Minus swap/Minus zero/Joint/Retention/Pass",
              [[key,*[interval(z[name]) for name in ("exact","gain_swapped","gain_zero","joint","retention")],z["pass"]]
               for key,z in arm["cells"].items()])
    return "\n".join(lines).rstrip()+"\n"


if __name__=="__main__":
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        f.write(render(Path(sys.argv[1])))
