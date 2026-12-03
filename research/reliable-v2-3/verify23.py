"""Independent, NumPy-only replay of the sealed v2.3 native decisions."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V22 = HERE.parent / "expression-v2-2"
sys.path.insert(0, str(V22))
import verify22 as prev

old = prev.old
SEEDS = (201, 202)
ROLES = ("selected", "inherited", "v22", "matched")
LABELS = {f"{role}.{seed}" for role in ROLES for seed in SEEDS}
V22_HASHES = {s: row["sha256"] for s, row in old.read(V22 / "results/freeze.json")["checkpoints"].items()}


def paired_joint(rows, groups, bank="correct", metric="full"):
    """Each draw resamples a context containing both assignments and every queried key."""
    n = 1 + max(q for _, _, q in rows)
    return np.asarray([sum(all(rows[g,a,q][0][bank][metric] for q in range(n))
                           for a in (0,1))/2 for g in groups])


def compare_tables(own_rows, other_rows):
    old.must(set(own_rows) == set(other_rows), "Unpaired readout comparison")
    groups = sorted({g for g, _, _ in other_rows})
    return {metric: old.interval(paired_joint(own_rows, groups, metric=metric) -
                                 paired_joint(other_rows, groups, metric=metric))
            for metric in ("full", "restricted")}


def reference_comparison(rows, refs):
    """References cover deliberately fewer contexts. Pair the selected reader on that subset."""
    groups = sorted({g for g, _, _ in refs})
    n = 1 + max(q for _, _, q in refs)
    expected = {(g, a, q) for g in groups for a in (0,1) for q in range(n)}
    old.must(set(refs)==expected and expected<=set(rows), "Unpaired history control")
    result = {}
    for bank in ("intact","replay"):
        native = [np.mean([rows[g,a,q][0]["correct"]["full"] - refs[g,a,q][bank]
                           for a in (0,1) for q in range(n)]) for g in groups]
        joint = [np.mean([int(all(rows[g,a,q][0]["correct"]["full"] for q in range(n)))
                          - int(all(refs[g,a,q][bank] for q in range(n))) for a in (0,1)]) for g in groups]
        result[bank] = {"contexts": len(groups), "rows": len(refs),
                        "selected_minus_reference": old.interval(native),
                        "joint_selected_minus_reference": old.interval(joint)}
    return result


def check_extension(folder, status, books):
    summary = old.read(folder/"extension.json")
    raw = folder/"extended_predictions.jsonl"
    if status != "FULL":
        old.must(summary["status"]=="blocked" and summary["trials"]==0 and not raw.exists(), "Unqualified extension")
        return {"status": "blocked", "trials": 0}
    old.must(summary["status"] in ("complete", "time_limit"), "Qualified extension requires an attempt")
    seen = {}
    for r in old.iter_rows(raw) if raw.exists() else ():
        split,seed,g,a,task,bank = (r[k] for k in ("split","seed","group","assignment","task","bank"))
        book,groups = books[split]
        old.must(g in list(groups)[:8] and seed in SEEDS and a in (0,1) and task in ("position","two_token")
                 and bank in ("correct","swapped","zero"), "Unexpected extension case")
        spec = groups[g]["extension"][task]
        target,gen = r["target"],r["generated"]
        old.must(target==spec["targets"][a] and len(gen)==len(target)==(2 if task=="two_token" else 1)
                 and all(type(tok) is int and 0<=tok<248320 for tok in gen), "Invalid generated extension sequence")
        old.must(r["exact"] is (gen==target), "Wrong free-running exact-match receipt")
        prev.insert(seen, (split,seed,g,a,task,bank), (gen,int(gen==target)))
    if summary["status"]=="time_limit":
        return {"status": "time_limit", "trials": len(seen)}
    hits, contrasts = {}, {}
    for split,(_,groups) in books.items():
        for seed in SEEDS:
            for task in ("position","two_token"):
                def row(g,a,bank):
                    return seen[split,seed,g,a,task,bank]
                means = {}
                for bank in ("correct","swapped","zero"):
                    means[bank] = [sum(row(g,a,bank)[1] for a in (0,1))/2 for g in list(groups)[:8]]
                    hits[f"{split}/{seed}/{task}/{bank}"] = int(2*sum(means[bank]))
                for g in list(groups)[:8]:
                    for a in (0,1):
                        old.must(row(g,a,"correct")[0]==row(g,1-a,"swapped")[0], "Extension reciprocal swap")
                        old.must(row(g,a,"zero")[0]==row(g,1-a,"zero")[0], "Extension zero differs across twins")
                contrasts[f"{split}/{seed}/{task}"] = {
                    f"correct_minus_{bank}": old.interval(np.subtract(means["correct"],means[bank]))
                    for bank in ("swapped","zero")}
    old.same(summary["hits"],hits,"Extension exact counts")
    old.must(summary["trials"]==len(seen)==384,"Extension coverage")
    return {"status":"complete","trials":len(seen),"hits":hits,"contrasts":contrasts,"sha256":old.sha(raw)}


def raw_lanes(raw, books, complete):
    cells,refs = defaultdict(dict),defaultdict(dict)
    language = defaultdict(lambda:defaultdict(dict))
    storage, predictions, lang_scores, baseline = defaultdict(dict),defaultdict(dict),defaultdict(dict),{}
    timings = Counter()
    for r in old.iter_rows(raw):
        kind,split=r["type"],r["split"]
        book,groups=books[split]
        if kind in ("trial","reference"):
            ident=f"{r['facts']}/{r['delay']}/{r['interference']}"
            g,a,q=r["group"],r["assignment"],r["query"]
            old.must(ident in prev.CONDITIONS and g in groups,"Unknown measurement")
            lane=(g,a,q)
            observation=prev.compact(r,groups[g])
            if kind=="reference":
                prev.insert(refs[split,ident],lane,observation)
                continue
            label=r["model"]
            old.must(label in LABELS and r["tag"]=="sealed" and r["readout"]=="D", "Unknown native reader or stage")
            old.must(all(v["vocab_size"]==248320 for v in r["scores"].values()),"Wrong native vocabulary")
            role,seed=label.split(".")
            prev.insert(cells[split,ident,label],lane,observation)
            key=(split,ident,seed,lane)
            prev.insert(storage[key],role,prev.hashed(r["storage"]))
            if role in ("inherited","v22"):
                prev.insert(predictions[key],role,prev.hashed(r["scores"]))
            base_key=(split,ident,lane)
            value=prev.hashed(r["scores"]["none"])
            old.must(baseline.setdefault(base_key,value)==value, "Different reset scores on paired reader/seed")
        elif kind=="language":
            label=r["model"]
            old.must(label in LABELS and r["tag"]=="sealed", "Unknown language reader or stage")
            role,seed=label.split(".")
            i,b=r["item"],r["bank"]
            prev.insert(language[split,label][b],i,prev.language_item(r,book))
            gold=tuple(r[k] for k in ("target","base_target_logit","base_log_partition","base_winner"))
            old.must(baseline.setdefault((split,i,"prompt"),gold)==gold,"Different ordinary reference")
            if role in ("inherited","v22"):
                prev.insert(lang_scores[split,seed,i,b],role,prev.hashed({k:v for k,v in r.items() if k!="model"}))
        elif kind in ("timing","reference_timing"):
            old.must(math.isfinite(r["seconds"]) and r["seconds"]>=0 and r["state_bytes"]==523280, "Invalid timing")
            timings[kind]+=1
        else:
            raise ValueError("Unknown row type")
    for row in storage.values():
        old.must(len(set(row.values()))==1 and (not complete or set(row)==set(ROLES)), "Writer diagnostics differ or missing")
    for rows in (predictions,lang_scores):
        for row in rows.values():
            old.must(len(set(row.values()))==1 and (not complete or set(row)=={"inherited","v22"}),
                     "Initialization and direct v2.2 controls differ or missing")
    return cells,refs,language,dict(timings),sum(len(v)==4 for v in storage.values())


def check_provenance(folder, summary):
    selection_path=folder.parent/"fit/selection.json"
    selection=old.read(selection_path)
    old.must(selection["ready_for_seal"] is True, "Selection was not frozen")
    width=selection["selected_width"]
    old.must(width in (4,8,16,32) and type(selection["selected_distill"]) is bool,"Unknown deployed interface")
    mode="region" if selection["selected_distill"] else "plain"
    opposite_mode="plain" if selection["selected_distill"] else "region"
    old.must(selection["selected_arm"]==f"w{width}_{mode}" and selection["opposite_arm"]==f"w{width}_{opposite_mode}",
             "Comparator changes width or supervision pairing")
    freeze_path=folder.parent/"freeze.json"
    if freeze_path.is_file():
        freeze=old.read(freeze_path)
        old.must(freeze["selection_sha256"]==old.sha(selection_path) and
                 all(freeze[k]==selection[k] for k in ("checkpoints","opposite_checkpoints")),"Published selection mismatch")
    for seed in SEEDS:
        s=str(seed)
        p=summary["provenance"][s]
        old.must(p["v21_sha256"]==prev.V21_HASHES[s] and p["v22_sha256"]==V22_HASHES[s],"Historical source identity")
        old.must(p["directions"]==width and p["selected_sha256"]==selection["checkpoints"][s]["sha256"] and
                 p["matched_sha256"]==selection["opposite_checkpoints"][s]["sha256"], "Selection/sibling identities")
    return selection


def recount(folder, panels):
    folder,panels=Path(folder),Path(panels)
    summary=old.read(folder/"summary.json")
    raw=folder/"qualification.jsonl.gz"
    raw_sha=old.sha(raw)
    old.must(summary["raw_sha256"]==raw_sha, "Native archive digest")
    old.must(summary["status"] in ("INCOMPLETE","FULL","HOLD"), "Unknown decision")
    complete=summary["status"]!="INCOMPLETE"
    old.check_reset(summary["reset_receipt"])
    old.same(old.read(folder/"reset.json"),summary["reset_receipt"],"Separate reset parity record")
    selection=check_provenance(folder,summary)
    catalogue=prev.separate_books(panels,("train","dev","A","B"))
    books={s:catalogue[s] for s in ("A","B")}
    old.must(set(books)==set(summary["panels"]) and all(len(g)==24 for _,g in books.values()),"Holdout coverage")
    cells,refs,language,timings,matched_storage=raw_lanes(raw,books,complete)
    checked=0
    details={}
    passed={}
    for split,(_,groups) in books.items():
        panel=summary["panels"][split]
        keys=set(panel["cells"])
        old.must(keys<=set(prev.CONDITIONS) and (not complete or keys==set(prev.CONDITIONS)), "Missing tasks")
        table={}
        langs={}
        details[split]={"seeds":{}, "reference_counts":panel["references"]}
        for ident in keys:
            by=panel["cells"][ident]
            old.must(set(by)==LABELS,"Missing reader")
            old.same(old.read(folder/"cells"/(split+"_"+ident.replace("/","_")+".json")),by,"Separate cell file")
            n=int(ident.split("/")[0])
            for label in sorted(LABELS):
                rows=cells[split,ident,label]
                cell=old.rebuild_cell(rows)
                old.must(len(rows)==len(groups)*2*n and set(cell["groups"])==set(groups),"Native group/assignment coverage")
                old.same(by[label],cell,"Independent cell "+split+"/"+ident+"/"+label)
                table[ident,label]=cell
                checked+=1
        for ident,counts in panel["references"].items():
            ns,ds,_=ident.split("/")
            n,d=int(ns),int(ds)
            rr=refs[split,ident]
            old.must(set(rr)=={(g,a,q) for g in list(groups)[:1 if d else 4] for a in (0,1) for q in range(n)},
                     "Reference scope")
            old.same(counts,{b:{"n":len(rr),"hits":sum(r[b] for r in rr.values())} for b in ("intact","replay")},
                     "Reference counts")
        if "language" in panel:
            old.must(set(panel["language"])==LABELS, "Language control labels")
            for label in LABELS:
                langs[label]=prev.rebuild_language(language[split,label])
                old.same(panel["language"][label],langs[label],"Independent language estimates")
        if complete:
            old.must(set(panel["references"])==keys and set(langs)==LABELS, "Missing language/references")
        passed[split]={}
        for seed in SEEDS:
            label=f"selected.{seed}"
            flags={}
            info={"counts":{}, "joint_contrasts":{}, "matched_reference":{}, "language":langs.get(label)}
            details[split]["seeds"][str(seed)]=info
            for ident in sorted(keys):
                own=table[ident,label]
                rows=cells[split,ident,label]
                counts=prev.joint_table(rows)
                info["counts"][ident]=counts
                if ident.startswith("2/"):
                    old.same(counts["correct"]["full"]["joint_interval"], own["joint"],"Both-key primary")
                info["joint_contrasts"][ident]={}
                for role in ROLES[1:]:
                    other_label=f"{role}.{seed}"
                    other=table[ident,other_label]
                    paired=panel["training_contrasts"][ident][str(seed)][role]
                    for key,field in (("full","group_full"),("nll","group_nll"),("full_margin","group_margin")):
                        old.same(paired[key],old.interval(np.subtract(own[field],other[field])),"Paired "+key)
                    info["joint_contrasts"][ident][role]=compare_tables(rows,cells[split,ident,other_label])
                if ident in panel["references"]:
                    info["matched_reference"][ident]=reference_comparison(rows,refs[split,ident])
                ns,ds,_=ident.split("/")
                if f"{ns}/0/immediate" in keys:
                    flags[ident]=prev.gate(own,table[f"{ns}/0/immediate",label],int(ns),int(ds))
            if complete:
                ok=langs[label]["pass"] and all(f["pass"] for f in flags.values())
                old.same(panel["gates"][str(seed)],{"cells":flags,"language_pass":langs[label]["pass"],"pass":ok},"Primary gates")
                passed[split][str(seed)]=ok
            info["flags"]=flags
    if complete:
        expected="FULL" if all(v for seed_rows in passed.values() for v in seed_rows.values()) else "HOLD"
        old.must(summary["status"]==expected and all(summary["cache_parity_batches"][s]>0 for s in books), "Seal decision or cache parity")
    old.must(summary["runtime_resources"]["frozen_parameters_requiring_grad"]==0,"Frozen runtime")
    return {"decision":summary["status"], "raw_sha256":raw_sha, "selected_arm":selection["selected_arm"],
            "opposite_arm":selection["opposite_arm"],"panels":passed,"native_cells":checked,
            "native_rows":sum(len(v) for v in cells.values()),"reference_rows":sum(len(v) for v in refs.values()),
            "language_rows":sum(len(v) for x in language.values() for v in x.values()),
            "matched_storage_lanes":matched_storage,"timings":timings,"details":details,
            "extension":check_extension(folder,summary["status"],books),
            "limits":"Ranks, native winners, largest rival and full log partition are forward-time receipts. Remaining noncandidate logits were not archived. The two trained seeds share contexts within each panel."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--panels",type=Path,default=HERE/"panels")
    parser.add_argument("--output",type=Path)
    options=parser.parse_args()
    result=recount(options.archive,options.panels)
    if options.output:
        with options.output.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("extension","details")},allow_nan=False))


if __name__=="__main__":
    main()
