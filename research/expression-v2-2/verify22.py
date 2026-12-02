"""Recount native predictions, paired intervals, controls and gates from numerical archives."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import paths22
import verify21 as old

SEEDS = (201, 202)
ROLES = ("selected", "inherited", "v21")
CONDITIONS = tuple(f"{n}/{d}/{k}" for n in (1,2) for d in (0,2,8,32)
                   for k in (("immediate",) if d==0 else ("unrelated","competing")))
V21_HASHES = {s:r["sha256"] for s,r in old.read(paths22.V21/"results/freeze.json")["checkpoints"].items()}


def load_book(directory, split):
    path = directory/(split+".json")
    old.must(old.sha(path)==old.read(directory/"sha256.json")[path.name],"Sealed panel hash")
    book = old.read(path)
    groups = {g["group"]:g for g in book["groups"]}
    old.must(book["split"]==split and len(groups)==len(book["groups"]) and len(book["language"])==32,
             "Unexpected panel or duplicate group")
    return book, groups


def semantic_target(group, facts, assignment, query):
    """Trace the asked identifier to the last token in its actual stored statement."""
    old.must(assignment in (0,1) and facts in (1,2) and 0<=query<facts,"Invalid lane")
    asked = group["questions"][query][1]
    ids = [pos for pos in group["order"] if pos<facts]
    old.must(sorted(ids)==list(range(facts)),"Invalid physical fact order")
    def lookup(twin):
        facts_by_key = {group["facts"][str(twin)][pos][1]:group["facts"][str(twin)][pos][-1] for pos in ids}
        old.must(len(facts_by_key)==facts and asked in facts_by_key,"Missing or ambiguous asked key")
        return facts_by_key[asked]
    true, foil = lookup(assignment), lookup(1-assignment)
    old.must(true!=foil,"Twins need different targets")
    return true, foil


def hashed(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")).digest()


def compact(row, group):
    truth = semantic_target(group,row["facts"],row["assignment"],row["query"])
    old.must(truth==(row["target"],row["foil"]),"Answer disagrees with named fact")
    measures = old.check_trial(row,group)
    if row["type"]=="reference":
        old.must(row["state_bytes"]==523280,"Wrong replay budget")
        # Every primary history plus query fits in the registered replay ring.
        old.must(row["scores"]["intact"]==row["scores"]["replay"],"Short history lost replay tokens")
        return {b:m["full"] for b,m in measures.items()}
    old.must(row["writer"]=="ridge62" and row["zero_matches_disabled_residual"] is True,"Changed writer or zero baseline")
    return old.compact(row,measures)


def language_item(row, book):
    item=row["item"]; old.must(0<=item<len(book["language"]) and row["bank"] in ("zero","carried"),"Language index/arm")
    old.must(row["target"]==book["language"][item]["ids"][-1],"Wrong language target")
    vals=[row[k] for k in ("target_logit","log_partition","base_target_logit","base_log_partition")]
    old.must(all(math.isfinite(x) for x in vals),"Nonfinite language score")
    z,Z,b,B=vals
    old.must(Z>=z-1e-5 and B>=b-1e-5,"Invalid language partition")
    if row["bank"]=="zero":
        old.must((z,Z,row["winner"])==(b,B,row["base_winner"]),"Zero bank changed native language scores")
    return (Z-z)-(B-b)


def rebuild_language(rows):
    estimates={}
    for b in ("zero","carried"):
        data=rows[b]
        old.must(set(data)==set(range(32)),"Missing or duplicate language item")
        estimates[b]=old.interval([data[i] for i in range(32)])
    estimates["pass"]=all(estimates[b]["ci95"][1]<=.25 for b in ("zero","carried"))
    return estimates


def gate(cell, immediate, facts, delay):
    retention = old.interval(np.asarray(cell["group_full"])-.8*np.asarray(immediate["group_full"])) if delay else None
    flags = {"accuracy_pass":cell["own_full"]["mean"]>=(.65 if delay else .80),
             "binding_pass":facts==1 or (cell["D"]["ci95"][0]>0 and cell["joint"]["mean"]>=.8),
             "bank_specific_pass":all(cell["gains"][b+"_full"]["ci95"][0]>0 for b in ("swapped","zero")),
             "retention_pass":retention is None or retention["ci95"][0]>=-1e-12}
    return {**flags,"paired_retention":retention,"pass":all(flags.values())}


def joint_table(lanes):
    counts={}
    groups=sorted({g for g,a,q in lanes})
    n=1+max(q for g,a,q in lanes)
    for bank in ("correct","swapped","zero","none"):
        info={}; counts[bank]=info
        for metric in ("full","restricted"):
            hits=[[sum(lanes[g,a,q][0][bank][metric] for q in range(n)) for a in (0,1)] for g in groups]
            joint=[sum(x==n for x in pair)/2 for pair in hits]
            info[metric]={"hits":sum(sum(pair) for pair in hits),"n":len(lanes),"paired_assignments":len(groups)*2,
                          "all_queried_keys_hits":round(sum(joint)*2),"joint_interval":old.interval(joint)}
    return counts


def insert(table, pos, value):
    old.must(pos not in table,"Duplicate archived lane")
    table[pos]=value


def recount(folder, panels):
    raw=folder/"qualification.jsonl.gz"; summary=old.read(folder/"summary.json")
    raw_sha=old.sha(raw)
    old.must(raw_sha==summary["raw_sha256"],"Changed raw predictions")
    old.check_reset(summary["reset_receipt"])
    old.same(old.read(folder/"reset.json"),summary["reset_receipt"],"Reset archive")
    all_books=separate_books(panels,("train","dev","A","B"))
    books={s:all_books[s] for s in ("A","B")}
    old.must(set(summary["panels"])==set(books),"Wrong panels")
    old.must(all(len(g)==24 for _,g in books.values()),"Unexpected holdout size")
    arms={i["arm"] for i in summary["provenance"].values()}
    old.must(len(arms)==1 and arms<=set("ABCD"),"Mismatched winner")
    fit=folder.parent/"fit"; selected=old.read(fit/"selection.json")
    old.must(selected["ready_for_seal"] and selected["selected_arm"] in arms,"Selection changed")
    for s in SEEDS:
        p=summary["provenance"][str(s)]
        old.must(p["v21_sha256"]==V21_HASHES[str(s)] and p["selected_sha256"]==selected["checkpoints"][str(s)]["sha256"],
                 "Changed source or selected checkpoint")
    labels={r+"."+str(seed) for r in ROLES for seed in SEEDS}
    cells=defaultdict(dict); refs=defaultdict(dict); langs=defaultdict(lambda:defaultdict(dict))
    scores=defaultdict(dict); storage=defaultdict(dict); language_witness=defaultdict(dict); timing=Counter()
    for row in old.iter_rows(raw):
        kind=row["type"]; panel=row["split"]; book,groups=books[panel]
        if kind in ("trial","reference"):
            group,row_a,row_q=row["group"],row["assignment"],row["query"]
            ident=f"{row['facts']}/{row['delay']}/{row['interference']}"
            old.must(ident in CONDITIONS and group in groups,"Unknown condition or group")
            lane=(group,row_a,row_q); data=compact(row,groups[group])
            if kind=="reference":
                insert(refs[panel,ident],lane,data)
                continue
            m=row["model"]; role,seed=m.split(".")
            old.must(m in labels and row["tag"]=="sealed","Trial role or phase")
            old.must(row["readout"]==("corrected" if role=="v21" else selected["selected_arm"]),
                     "Incorrect read interface label")
            insert(cells[panel,ident,m],lane,data)
            key=(panel,ident,seed,lane)
            storage[key][role]=hashed(row["storage"])
            scores[key][role]=hashed(row["scores"])
        elif kind=="language":
            m=row["model"]; role,seed=m.split(".")
            old.must(m in labels and row["tag"]=="sealed","Language role or phase")
            i,b=row["item"],row["bank"]
            insert(langs[panel,m][b],i,language_item(row,book))
            language_witness[panel,seed,i,b][role]=hashed({k:v for k,v in row.items() if k!="model"})
        elif kind in ("timing","reference_timing"):
            old.must(math.isfinite(row["seconds"]) and row["seconds"]>=0,"Invalid native timing")
            timing[kind]+=1
        else:
            raise ValueError("Unknown qualification evidence type")
    complete=summary["status"]!="INCOMPLETE"
    for key,units in storage.items():
        old.must(len(set(units.values()))==1,"Frozen ridge trace differs across readouts")
        if complete:
            old.must(set(units)==set(ROLES),"Missing state comparator")
    for units in list(scores.values())+list(language_witness.values()):
        if "v21" in units and "inherited" in units:
            old.must(units["v21"]==units["inherited"],"Historical and initialized logits differ")
        if selected["selected_arm"]=="A" and "selected" in units and "v21" in units:
            old.must(units["selected"]==units["v21"],"Frozen selected A drift")
    checked=0; gates={}; tallies={}; latched={}
    for s,(book,groups) in books.items():
        panel=summary["panels"][s]; keys=set(panel["cells"])
        old.must(keys<=set(CONDITIONS) and (not complete or keys==set(CONDITIONS)),"Task coverage")
        table={}; lang={}; tallies[s]={}
        for ident in sorted(keys):
            n,d,_=ident.split("/"); n=int(n);d=int(d)
            raw_copy=old.read(folder/"cells"/(s+"_"+ident.replace("/","_")+".json"))
            old.must(raw_copy==panel["cells"][ident],"Separate cell receipt differs")
            old.must(set(raw_copy)==labels,"Missing role")
            for m in labels:
                rows=cells[s,ident,m]; cell=old.rebuild_cell(rows)
                old.must(set(cell["groups"])==set(groups),"Missing contexts")
                old.same(raw_copy[m],cell,"Group bootstrap "+s+"/"+ident+"/"+m)
                checked+=1; table[ident,m]=cell
                if m.startswith("selected."):
                    counts=joint_table(rows)
                    if n==2:
                        old.same(counts["correct"]["full"]["joint_interval"],cell["joint"],"Independent both-key accuracy")
                    tallies[s].setdefault(m,{})[ident]=counts
            for seed in SEEDS:
                own=table[ident,"selected."+str(seed)]
                for role in ROLES[1:]:
                    other=table[ident,role+"."+str(seed)]
                    for metric,field in (("full","group_full"),("nll","group_nll"),("full_margin","group_margin")):
                        old.same(panel["training_contrasts"][ident][str(seed)][role][metric],
                                 old.interval(np.subtract(own[field],other[field])),"Training contrast")
        for ident,hits in panel["references"].items():
            ns,ds,_=ident.split("/");n,d=int(ns),int(ds); g=list(groups)[:1 if d else 4]
            observed=refs[s,ident]
            old.must(set(observed)=={(i,a,q) for i in g for a in (0,1) for q in range(n)},"Reference scope")
            old.same(hits,{b:{"n":len(observed),"hits":sum(v[b] for v in observed.values())} for b in ("intact","replay")},
                     "Reference counts")
        if "language" in panel:
            for m in labels:
                lang[m]=rebuild_language(langs[s,m]);old.same(panel["language"][m],lang[m],"Language estimate")
        if complete:
            old.must(set(panel["references"])==set(CONDITIONS) and set(lang)==labels,"Missing reference/language control")
            gates[s]={};latched[s]={}
            for seed in SEEDS:
                m="selected."+str(seed); flags={}
                for ident in CONDITIONS:
                    n,d,_=ident.split("/");flags[ident]=gate(table[ident,m],table[n+"/0/immediate",m],int(n),int(d))
                passes=lang[m]["pass"] and all(item["pass"] for item in flags.values())
                old.same(panel["gates"][str(seed)],{"cells":flags,"language_pass":lang[m]["pass"],"pass":passes},"Panel gate")
                gates[s][str(seed)]=passes
                latched[s][str(seed)]={"language":lang[m],"relative_retention_cells":sum(x["retention_pass"] for k,x in flags.items() if k.split("/")[1]!="0"),
                                      "bank_specific_cells":sum(x["bank_specific_pass"] for x in flags.values()),
                                      "crossed_binding_cells":sum(x["binding_pass"] for k,x in flags.items() if k.startswith("2/"))}
    if complete:
        expected="FULL" if all(x for pp in gates.values() for x in pp.values()) else "HOLD"
        old.must(summary["status"]==expected,"Primary decision")
        old.must(all(summary["cache_parity_batches"][s]>0 for s in books),"Missing native cache check")
    old.must(summary["runtime_resources"]["frozen_parameters_requiring_grad"]==0,"Base model gradients")
    extension=old.read(folder/"extension.json")
    if summary["status"]!="FULL":
        old.must(extension["status"]=="blocked" and extension["trials"]==0,"Unqualified extension")
    return {"status":summary["status"],"raw_sha256":raw_sha,"selected_arm":selected["selected_arm"],"panels":gates,
            "native_cells":checked,"native_trials":sum(len(x) for x in cells.values()),"gate_counts":latched,
            "reference_rows":sum(len(x) for x in refs.values()),"language_rows":sum(len(b) for x in langs.values() for b in x.values()),
            "matched_storage_lanes":sum(len(t)==3 for t in storage.values()),"timings":dict(timing),
            "selected_counts":tallies,"limitations":"Unrestricted logits outside the candidates and logged rivals were omitted. The global rank, winner and partition are original measurement receipts. State trace equality covers the recorded diagnostics."}


def separate_books(panels, splits):
    """In development only train and dev may be opened; seal permits all four."""
    catalogue = {s:load_book(panels,s) for s in splits}
    vocab_seen,history_seen,language_seen=set(),set(),set()
    for split,(book,groups) in catalogue.items():
        target_ids={y for g in groups.values() for y in g["candidates"]}
        histories={tuple(sum((g["facts"][str(a)][i] for i in g["order"] if i<2),[]))
                   for g in groups.values() for a in (0,1)}
        ordinary={tuple(p["ids"]) for p in book["language"]}
        old.must(not vocab_seen&target_ids and not history_seen&histories and not language_seen&ordinary,
                 "Splits share a cue pool, crossed history, or ordinary prompt")
        vocab_seen.update(target_ids);history_seen.update(histories);language_seen.update(ordinary)
    return catalogue


def provenance(fit, panels):
    """Check source identity, oracle teacher admissions and train/dev provenance."""
    catalogue=separate_books(panels,("train","dev"))
    limits=old.read(fit/"oracle_summary.json"); tol=limits["limits"]["head_atol"]
    groups_by_split={s:list(g)[:n] for s,n in (("train",8),("dev",4)) for _,g in (catalogue[s],)}
    counts=Counter();teachers=Counter();seen=set(); accepted=set(); native=Counter()
    for row in old.iter_rows(fit/"oracle_rows.jsonl"):
        s,seed,g,a,q=(row[k] for k in ("split","seed","group","assignment","query"))
        old.must(s in groups_by_split and g in groups_by_split[s] and seed in SEEDS,
                 "Oracle row outside its permitted supervision or monitoring groups")
        key=s,seed,g,a,q
        old.must(key not in seen,"Duplicate oracle stream")
        seen.add(key);counts[s]+=1
        old.must(semantic_target(catalogue[s][1][g],2,a,q)==(row["target"],row["foil"]),"Oracle target binding")
        old.must((s=="dev")==("gain" in row),"Ray diagnostic uses incorrect partition")
        old.must(isinstance(row["projected_sha256"],str) and len(bytes.fromhex(row["projected_sha256"]))==32
                 and row["vocabulary"]==248320,"Projected head provenance")
        parity=all(n["effective_reordering_max_abs"]<=tol and
                   n["effective_reordering_winner_regret"]<=limits["limits"]["winner_tie_atol"]
                   for n in row["native"].values())
        old.must(parity==row["head_parity"],"Effective head parity receipt")
        reset=row["ordinary_native_vs_cached_reset"]
        reset_good=reset["max_abs"]<=tol and reset["same_winner"]
        native["head_parity"]+=int(parity);native["reset_parity"]+=int(reset_good)
        if row["teacher_returned"]:
            old.must(s=="train" and parity and reset_good and row["teacher_kind"] in ("max_margin","min_norm"),
                     "Invalid oracle teacher admission")
            sol=row["span"]["four_directions"][row["teacher_kind"]]
            nr=row["native"]["four_directions_"+row["teacher_kind"]]
            required_margin=sol["primal" if row["teacher_kind"]=="max_margin" else "actual_min_margin"]
            old.must(sol["native_positive_validated"] and nr["winner"]==row["target"] and
                     required_margin>limits["limits"]["positive_buffer"] and
                     nr["margin"]>limits["limits"]["positive_buffer"] and nr["norm_ratio"]<=4+1e-5
                     and nr["projected_max_abs"]<=tol and nr["projected_same_winner"] and
                     max(map(abs,sol["coeff"]))<=8+1e-8,"Invalid teacher head or budget witness")
            accepted.add((seed,g,a,q));teachers[str(seed)]+=1
        else:
            old.must(row["teacher_kind"] is None,"Nonadmitted row supplies a teacher")
    old.must(dict(counts)==limits["counts"] and sum(teachers.values())==limits["train_teachers"] and
             dict(native)==limits["head_checks"],"Geometry sample/teacher totals")
    if limits["status"]=="complete":
        old.must(counts=={"train":64,"dev":32},"Full geometry scope")
    protocol=old.read(fit/"optimizer_protocol.json")
    for seed in SEEDS:
        old.must(protocol["teacher_counts"][str(seed)]==teachers[str(seed)],"Wrong optimizer teacher cohort")
    uses=0
    for rec in old.iter_rows(fit/"training.jsonl.gz"):
        for arm in rec["models"]:
            keys=arm["distillation_cases"]
            old.must(not keys or arm["model"]=="D."+str(rec["seed"]),"Teacher fed to another arm")
            old.must(all((rec["seed"],*key) in accepted for key in keys),"Nonadmitted teacher used")
            uses+=len(keys)
    integrity=old.read(fit/"integrity.json")
    old.must(integrity["source_hashes"]==V21_HASHES,"Historic checkpoint identities")
    old.must(all(integrity["source_digests_after"][arm+"."+str(seed)]==protocol["frozen_source_digests"][str(seed)]
                 for arm in "ABCD" for seed in SEEDS),"Substrate tensor digest changed")
    return {"geometry_rows":dict(counts),"accepted_training_teachers":dict(teachers),"training_teacher_uses":uses,
            "native_head_checks":dict(native),"disjoint_panel_hashes":{s:old.sha(panels/(s+".json")) for s in catalogue},
            "geometry_status":limits["status"],"v21_checkpoints_sha256":V21_HASHES,
            "scope":"Projected-head parity and admitted interventions are forward-time receipts. oracle22.py replays archived projected coefficients where available."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--panels",type=Path,default=paths22.HERE/"panels")
    p.add_argument("--output",type=Path)
    p.add_argument("--provenance",action="store_true",help="Audit teacher and split provenance on a closed fit archive")
    a=p.parse_args()
    result=provenance(a.archive,a.panels) if a.provenance else recount(a.archive,a.panels)
    if a.output:
        with a.output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("selected_counts","gate_counts")},allow_nan=False))


if __name__=="__main__":
    main()
