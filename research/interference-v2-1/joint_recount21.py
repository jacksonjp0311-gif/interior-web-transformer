"""Post-fit descriptive audit of crossed answers on archived v2.1 fit or seal decisions.

Example: python -B joint_recount21.py --archive results/fit --panels panels
         --output joint-fit.json --report JOINT_FIT.md
The archived model-wide winner/rival/rank cannot be independently reranked.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def digest(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp,"sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def check(ok,why):
    if not ok:raise ValueError(why)


def summarize(book,group,assignment,key,row):
    # Use the actual question's key-bearing token, find the matching stored
    # statement in presentation order, and take its final token as the answer.
    values={}
    for a in ("0","1"):
        presented=[book["facts"][a][i] for i in book["order"] if i<2]
        ground={statement[1]:statement[-1] for statement in presented}
        check(len(ground)==2 and len(set(ground.values()))==2,"Invalid crossed facts")
        values[a]=ground
    keys=[seq[1] for seq in book["questions"][:2]]
    y, foil=values[str(assignment)][key],values[str(1-assignment)][key]
    v0,v1=[values["0"][k] for k in keys]
    check((row["target"],row["foil"],row["v0"],row["v1"])==(y,foil,v0,v1),"Wrong semantic labels")
    scores=row["scores"]["correct"];cand=row["candidates"]
    check(cand==book["candidates"] and len(set(cand))==32,"Candidate pool mismatch")
    def source(word):
        if word==y:return "true_target"
        if word==foil:return "paired_foil"
        return "another_candidate" if word in cand else "outside_32"
    for bank in ("correct","swapped"):
        s=row["scores"][bank]
        zs=dict(zip(cand,s["candidate_logits"],strict=True))
        check(s["target_logit"]==zs[y] and s["restricted_winner"]==max(cand,key=zs.get),"Wrong fixed-recipient logits")
        check((s["rank"]==1)==(s["winner"]==y) and s["rival"]!=y,"Wrong fixed-recipient rank/rival")
        check(s["winner"]==y or s["rival"]==s["winner"],"Wrong strongest rival on missed target")
        check(math.isclose(s["target_logit"]-s["rival_logit"],s["full_margin"],abs_tol=1e-5),"Wrong native margin")
    z=dict(zip(cand,scores["candidate_logits"],strict=True))
    best=max(cand,key=z.get);check(best==scores["restricted_winner"],"32-way winner disagrees")
    check(scores["target_logit"]==z[y],"Target logit disagrees")
    fullhit=scores["winner"]==y
    check(fullhit==(scores["rank"]==1),"Global rank contradicts native winner")
    check(scores["winner"] not in z or z[scores["winner"]]==max(z.values()),"Global winner contradicts 32-way ordering")
    def witness(s):
        return (tuple(s["candidate_logits"]),s["winner"],s["log_partition"])
    position=[idx for idx in book["order"] if idx<2].index(keys.index(key))
    return {"group":group,"key":key,"query_index":keys.index(key),"store_position":position,"target":y,"values":[v0,v1],
            "full":int(fullhit),"in32":int(best==y),"winner":scores["winner"],"restricted_winner":best,"rank":scores["rank"],
            "rival":scores["rival"],"rival_source":source(scores["rival"]),"winner_source":source(scores["winner"]),
            "swapped_full":int(row["scores"]["swapped"]["winner"]==y),"swapped_in32":int(row["scores"]["swapped"]["restricted_winner"]==y),
            "truth_margin":z[y]-z[foil],"fixed_gap":z[v0]-z[v1],"witness":witness(scores),
            "reciprocal":witness(row["scores"]["swapped"])}


def reconstruct(records):
    groups=sorted({g for g,a,key in records})
    hist={k:Counter() for k in ("full","in32")}
    alternative=0; four=0; gaps=[]; canonical=[]; value_pattern=Counter()
    patterns=defaultdict(Counter); joint_pairs=Counter(); assignment_rows=[]
    wrong_winners=Counter();rivals=Counter();miss_source=Counter();rival_ids=defaultdict(Counter)
    pattern_names=("neither","first_only","second_only","both")
    for g in groups:
        keys=sorted({key for gg,a,key in records if gg==g},key=lambda key:records[g,0,key]["query_index"])
        check(len(keys)==2 and all((g,a,k) in records for a in (0,1) for k in keys),"Missing 2 × 2 cell")
        right=[[] for _ in range(2)]
        gaps.append(mean(records[g,a,k]["truth_margin"] for a in (0,1) for k in keys))
        canonical.append((records[g,0,keys[0]]["fixed_gap"]-records[g,1,keys[0]]["fixed_gap"]
                          -records[g,0,keys[1]]["fixed_gap"]+records[g,1,keys[1]]["fixed_gap"])/4)
        for a in (0,1):
            sequence=sorted(keys,key=lambda k:records[g,a,k]["store_position"])
            pair={}
            for k in keys:
                w=records[g,a,k]
                check(w["reciprocal"]==records[g,1-a,k]["witness"],"Swapped forecast disagrees with actual twin")
                if w["full"]:right[a].append(w["target"])
                else:
                    miss_source[w["winner_source"]]+=1;wrong_winners[w["winner"]]+=1
                rivals[w["rival_source"]]+=1;rival_ids[w["rival_source"]][w["rival"]]+=1
            for metric in ("full","in32","swapped_full","swapped_in32"):
                for typ,ordered in (("semantic_query",keys),("fact_presentation",sequence)):
                    ix=records[g,a,ordered[0]][metric]+2*records[g,a,ordered[1]][metric]
                    patterns[metric+"/"+typ][pattern_names[ix]]+=1
                    pair[metric+"/"+typ]=pattern_names[ix]
            joint_pairs[(pair["full/semantic_query"]=="both",pair["in32/semantic_query"]=="both")]+=1
            assignment_rows.append({"group":g,"assignment":a,
                                    "queried_ids_by_key_order":keys,"queried_ids_by_presentation":sequence,
                                    "outcomes":pair})
            for metric in hist:
                hist[metric][sum(records[g,a,k][metric] for k in keys)]+=1
        alternative+=sum(all(records[g,a,k]["full"] for a in (0,1)) for k in keys)
        four+=int(all(records[g,a,k]["full"] for k in keys for a in (0,1)))
        if all(len(x)==1 for x in right):
            value_pattern["both_assignments_one_hit_same_value" if right[0]==right[1] else "both_assignments_one_hit_different_values"]+=1
        else:
            value_pattern["other_pattern"]+=1
    check(all(abs(a-b)<1e-12 for a,b in zip(gaps,canonical,strict=True)),"True-vs-foil mean differs from signed D")
    return {"groups":len(groups),"rows":len(records),"assignments":len(groups)*2,
            "assignment_full_hits_histogram_0_1_2":[hist["full"][i] for i in (0,1,2)],
            "assignment_32way_hits_histogram_0_1_2":[hist["in32"][i] for i in (0,1,2)],
            "both_assignments_same_key_full":alternative,"all_four_full":four,"D":mean(gaps),
            "selected_value_pattern_across_assignments":dict(value_pattern),
            "pattern_counts":{metric:{k:c[k] for k in pattern_names} for metric,c in patterns.items()},
            "paired_joint_full_vs_32way":{f"full={int(f)}/32way={int(r)}":joint_pairs[f,r] for f in (False,True) for r in (False,True)},
            "unrestricted_miss_winner_sources":dict(miss_source),"strongest_non_target_sources":dict(rivals),
            "most_common_wrong_native_id_counts":wrong_winners.most_common(5),
            "top_rival_ids_per_source":{key:cnt.most_common(5) for key,cnt in rival_ids.items()},
            "assignments_by_group":assignment_rows}


def anonymous_example(rows,group):
    examples=[]
    for a in (0,1):
        lane=sorted([r for (g,aa,k),r in rows.items() if g==group and a==aa],key=lambda r:r["query_index"])
        observed=[]
        for r in lane:
            def name(token):
                return "A" if token==r["values"][0] else ("B" if token==r["values"][1] else "other#"+str(token))
            observed.append({"key":"K"+str(r["query_index"]),"key_token":r["key"],
                             "chronological_fact_position":r["store_position"]+1,
                             "answer":name(r["target"]),"native":name(r["winner"]),
                             "candidate":name(r["restricted_winner"]),"rank":r["rank"],
                             "rival":name(r["rival"]),"rival_pool":r["rival_source"],
                             "fixed_A_minus_B_logits":r["fixed_gap"]})
        examples.append({"assignment":a,"keys":observed})
    return {"group":group,"rows":examples}


def recount(folder,panels):
    if (folder/"qualification.jsonl.gz").exists():
        raw=folder/"qualification.jsonl.gz"
        report=read_json(folder/"summary.json")
        check(digest(raw)==report["raw_sha256"] if "raw_sha256" in report else True,"Raw digest mismatch")
        books=("A","B");source={(s,"sealed"):report["panels"][s]["cells"] for s in books}
        chosen="selected.";current="sealed";stage="qualification"
        allow_partial=report["status"]=="INCOMPLETE"
    else:
        raw=folder/"development.jsonl.gz"
        cfg=read_json(folder/"selection.json")
        check(cfg["ready_for_seal"],"A completed development selection is required")
        books=("dev",);current=f"selection-step{cfg['common_step']}"
        source={("dev",current):read_json(folder/"validation.json")["models"],
                ("dev","matched-comparators"):read_json(folder/"comparators.json")}
        chosen=cfg["writer"]+"."+cfg["readout"]+".";stage="development";allow_partial=False
    panel_files={s:panels/(s+".json") for s in books}
    pins=read_json(panels/"sha256.json")
    for name,path in panel_files.items():
        check(digest(path)==pins[path.name],"Frozen panel digest mismatch")
    data={s:{g["group"]:g for g in read_json(f)["groups"]} for s,f in panel_files.items()}
    cells=defaultdict(dict)
    with gzip.open(raw,"rt",encoding="utf8") as stream:
        for line in stream:
            r=json.loads(line)
            if r["type"]!="trial" or (r["split"],r["tag"]) not in source or r["facts"]!=2:continue
            g,a0,q=r["group"],r["assignment"],r["query"]
            book=data[r["split"]][g]
            k=book["questions"][q][1]
            case=g,a0,k
            scope=(r["split"],r["tag"],r["delay"],r["interference"],r["model"])
            check(case not in cells[scope],"Duplicate assignment, key or query")
            cells[scope][case]=summarize(book,g,a0,k,r)
    measurements={};examples={};disagreements=0
    selected={};partial={}
    expected={(s,tag,int(ident.split("/")[1]),ident.split("/")[2],m) for (s,tag),scopes in source.items()
              for ident,bymodel in scopes.items() if ident.startswith("2/") for m in bymodel}
    check(expected.issubset(cells) if allow_partial else expected==set(cells),"Incomplete native cell grid")
    for key,records in sorted(cells.items()):
        split,tag,d,noise,m=key
        ident=f"2/{d}/{noise}";name=f"{split}/{tag}/{ident}/{m}"
        if key not in expected:
            partial[name]=len(records);continue
        saved=source[split,tag][ident][m]; trial=reconstruct(records)
        check(set(g for g,a0,k in records)==set(saved["groups"]),"Group identities differ")
        check(trial["rows"]==saved["trials"],"Trial count differs")
        joint=trial["assignment_full_hits_histogram_0_1_2"][-1]/trial["assignments"]
        check(math.isclose(joint,saved["joint"]["mean"]),"Joint score differs from archived score")
        check(math.isclose(trial["D"],saved["D"]["mean"],abs_tol=1e-11),"Cue contrast differs from archived score")
        check(math.isclose(trial["both_assignments_same_key_full"]/trial["assignments"],saved["both_assignments_same_key"]["mean"]),
              "Axes or reciprocal accuracy disagree")
        check(math.isclose(trial["all_four_full"]/trial["groups"],saved["all_four"]["mean"]),"Four-way outcome differs")
        disagreements+=not math.isclose(joint,saved["both_assignments_same_key"]["mean"])
        trial["archived_full_joint_ci95"]=saved["joint"]["ci95"]
        trial["archived_D_ci95"]=saved["D"]["ci95"]
        measurements[name]=trial
        if tag==current and m.startswith(chosen):
            selected[name]={"split":split,"seed":int(m.rsplit(".",1)[1]),"condition":ident}
            if ident in ("2/0/immediate","2/32/competing"):
                examples[name]=[anonymous_example(records,g) for g in sorted(saved["groups"])[:3]]
    return {"stage":stage,"scope":"Final selected and comparator two-fact trials. Assignment is the unit for a joint answer, clustered within its group. Unrestricted winners and ranks are archived native receipts.",
            "raw_sha256":digest(raw),"panels_sha256":{k:digest(p) for k,p in panel_files.items()},
            "crossed_cells":len(measurements),"crossed_rows":sum(w["rows"] for w in measurements.values()),
            "partial_rows_omitted":partial,"cells_where_joint_and_transposed_differ":disagreements,
            "selected":selected,"cells":measurements,"examples":examples}


def write_report(obj,stream):
    lines=["# Descriptive audit of joint crossed answers", "",
           f"This {obj['stage']} recount checked {obj['crossed_rows']:,} crossed rows in {obj['crossed_cells']} complete native cells. In every completed cell, joint unrestricted recall, the transposed assignment/query statistic, all-four accuracy and signed D match the archived summaries. The two axes gave different joint rates in {obj['cells_where_joint_and_transposed_differ']} cells. This offline audit adds a descriptive breakdown and preserves the original decision thresholds.", "",
           "For each query, its actual key token identifies one of the presented fact statements. Its final token supplies the answer. The other assignment supplies the foil. The audit compares each swapped forecast with its twin’s actual correct-bank candidate logits, unrestricted winner and partition. D was computed both as the mean true-minus-foil logit and as the signed four-cell interaction. Presentation order was reconstructed from the frozen statement order. Neither scoring program is imported.", "",
           "Each denominator below counts paired assignments within groups. Both queries refer to the same assignment and state. K0 and K1 are the semantic query indices. Earlier and later denote chronological fact presentation. The machine-readable receipt retains anonymous key token IDs and every paired assignment pattern.", "",
           "| Panel | Seed | Condition | Only K0 / only K1 / both / neither, full | Only earlier / only later, full | Joint full | Joint 32-way | D | Unrestricted misses outside 32 |",
           "| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for name,meta in obj["selected"].items():
        if name not in obj["examples"]:continue
        w=obj["cells"][name];patterns=w["pattern_counts"];semantic=patterns["full/semantic_query"]
        chronology=patterns["full/fact_presentation"];n=w["assignments"]
        seq=" / ".join(str(semantic[x]) for x in ("first_only","second_only","both","neither"))
        miss=w["unrestricted_miss_winner_sources"]
        lines.append(f"| {meta['split']} | {meta['seed']} | {meta['condition']} | {seq} | {chronology['first_only']} / {chronology['second_only']} | {semantic['both']}/{n} | {patterns['in32/semantic_query']['both']}/{n} | {w['D']:.3f} | {miss.get('outside_32',0)}/{sum(miss.values())} |")
    lines+=["","## Anonymous matched examples","",
            "A and B refer to the two target IDs in the same group. Other numeric IDs are anonymous native vocabulary IDs. Each panel’s first archived group is shown at zero delay for its first seed. A rank of one is a native hit. The saved global winner, strongest rival and rank come from the original model run. The saved 32 logits permit an independent restricted reranking. They do not identify the semantics of a rival outside that pool.",""]
    for name,examples in obj["examples"].items():
        meta=obj["selected"][name]
        if meta["seed"]!=201 or meta["condition"]!="2/0/immediate":continue
        ex=examples[0]
        lines.append(f"**{meta['split']}, group {ex['group']}.**")
        lines+=["","| Assignment | Key | Presentation | Target | Native | 32-way | Target rank | Strongest rival |",
                "| ---: | --- | ---: | --- | --- | --- | ---: | --- |"]
        for assignment in ex["rows"]:
            for k in assignment["keys"]:
                lines.append(f"| {assignment['assignment']} | {k['key']} (ID {k['key_token']}) | {k['chronological_fact_position']} | {k['answer']} | {k['native']} | {k['candidate']} | {k['rank']} | {k['rival']} ({k['rival_pool']}) |")
        lines.append("")
    if obj["partial_rows_omitted"]:lines+=["The guard left incomplete cells. Their raw row counts are recorded separately, and no joint rate is assigned to those cells.",""]
    stream.write("\n".join(lines).rstrip()+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True);p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--report",type=Path)
    a=p.parse_args();obj=recount(a.archive,a.panels)
    with a.output.open("x",encoding="utf8",newline="\n") as out:json.dump(obj,out,separators=(",",":"),allow_nan=False);out.write("\n")
    if a.report:
        with a.report.open("x",encoding="utf8",newline="\n") as out:write_report(obj,out)
    print(json.dumps({k:obj[k] for k in ("stage","crossed_cells","crossed_rows","cells_where_joint_and_transposed_differ")}))


if __name__=="__main__":
    main()
