"""NumPy replay of the v2.4 gate optimization, development cells and selection."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import numpy as np

from paths24 import HERE, V22
from verify22 import (compact, gate, insert, language_item, load_book, old, rebuild_language,
                      semantic_target)
from verify21 import iter_rows, must, read, same

ARMS = ("A","B_direct","B_gate","C_direct","C_gate")
SEEDS = (201,202)
STEPS = 112
TASKS = [(n,d,t) for d in (0,2,8,32) for t in (("unrelated","competing") if d else ("immediate",)) for n in (1,2)]
MONITOR = ("1/0/immediate","2/0/immediate","2/8/competing")
VALIDATION = MONITOR + ("2/8/unrelated","2/32/unrelated","2/32/competing")
WEIGHTS = dict(ce=1.,joint=1.,donor=.4,language=.5)
LABELS = {f"{arm}.{seed}" for arm in ARMS for seed in SEEDS}


def close(x,y,atol=3e-5):
    if not np.allclose(x,y,atol=atol,rtol=3e-6):
        raise ValueError(f"Numeric receipt mismatch {x} vs {y}")


def expected_groups(book,seed,step):
    wanted = []
    for pos in (2*step-2,2*step-1):
        epoch,index = divmod(pos,64)
        groups = list(book["groups"])
        random.Random(210041+seed+epoch).shuffle(groups)
        wanted.append(groups[index])
    return wanted


def check_losses(row, train, seed, step):
    n,_,_ = TASKS[(step-1)%len(TASKS)]
    pairs = [(g,a,q) for g in expected_groups(train,seed,step) for a in (0,1) for q in range(n)]
    obs = row["observations"]
    ce, margins, contrast, preservation = [], [], [], []
    for i,(item,(g,a,q)) in enumerate(zip(obs,pairs,strict=True)):
        y,f = semantic_target(g,n,a,q)
        must((item["group"],item["assignment"],item["query"],item["target"],item["foil"]) ==
             (g["group"],a,q,y,f),"Incorrect training observation or label")
        j = item["donor_index"]
        must(j == i + (n if a == 0 else -n),"Wrong reciprocal donor")
        got = item["winner"] == y
        must((item["rank"]==1) == got and item["rival"] != y and
             (got or item["rival"] == item["winner"]),"Invalid training rank")
        margin = item["target_logit"]-item["rival_logit"]
        must(got == (margin>0 or (margin==0 and y<item["rival"])),"Winner/logit mismatch")
        must(item["rival_logit"] >= item["foil_logit"],"Competitor weaker than foil")
        margins.append(margin)
        close(item["native_ce"],item["log_partition"]-item["target_logit"],5e-4)
        ce.append(item["native_ce"])
        gap = item["target_logit"]-item["foil_logit"]
        donor_gap = obs[j]["foil_logit"]-obs[j]["target_logit"]
        contrast.append(max(0.,1.-gap+donor_gap))
    must(len(row["language"])==2,"Missing preservation prompt")
    for index,item in enumerate(row["language"]):
        i = (2*step+index+seed)%32
        must(item["item"] == i and item["target"] == train["language"][i]["ids"][-1],
             "Unexpected ordinary-language target")
        must(item["kl"] >= -5e-5,"Invalid ordinary-language KL")
        preservation.append(item["kl"]+max(0.,item["base_logp"]-item["logp"]))
    joint = 0. if n==1 else np.maximum(0.,1.-np.reshape(margins,(-1,2)).min(axis=1)).mean()
    terms = dict(ce=np.mean(ce),joint=joint,donor=np.mean(contrast),language=np.mean(preservation))
    must(set(row["terms"])==set(terms),"Unknown loss term")
    for k,v in terms.items():
        close(row["terms"][k],v)
    close(row["loss"],sum(WEIGHTS[k]*v for k,v in terms.items()))
    return len(obs)


def step_adam(record, step, previous):
    initial,m,v = previous
    close(record["before"], initial)
    grad = np.asarray(record["gradient"],dtype=float)
    must(grad.shape==(2,) and np.isfinite(grad).all(),"Invalid gate derivatives")
    clipped = grad * min(1., 1./(np.linalg.norm(grad)+1e-6))
    close(record["clipped"],clipped)
    m = .9*m + .1*clipped
    v = .999*v + .001*clipped**2
    change = .03*(m/(1.-.9**step))/(np.sqrt(v/(1.-.999**step))+1e-8)
    after = initial-change
    close(record["after"],after)
    return after,m,v


def training(folder,train):
    states = {}
    decisions = 0
    rows = iter_rows(folder/"training.jsonl.gz")
    for step in range(1,STEPS+1):
        for seed in SEEDS:
            row = next(rows)
            must((row["seed"],row["step"])==(seed,step),"Unmatched gate updates")
            must((row["facts"],row["delay"],row["interference"]) == TASKS[(step-1)%len(TASKS)],
                 "Unexpected training task")
            for arm,receipt in zip(("B_gate","C_gate"),row["models"],strict=True):
                name = f"{arm}.{seed}"
                must(receipt["model"]==name,"Wrong gate model")
                if step==1:
                    states[name] = (np.array([math.log(.30),1.]),np.zeros(2),np.zeros(2))
                decisions += check_losses(receipt,train,seed,step)
                states[name] = step_adam(receipt,step,states[name])
    must(next(rows,None) is None,"Excess update")
    return dict(updates=STEPS*len(states),training_decisions=decisions,
                final_parameters={k:v[0].tolist() for k,v in states.items()})


def development(folder,book,groups):
    scores = defaultdict(dict)
    ordinary = defaultdict(lambda:defaultdict(dict))
    for row in iter_rows(folder/"development.jsonl.gz"):
        name,tag = row["model"],row["tag"]
        must(row["split"]=="dev" and name in LABELS,"Wrong development split or label")
        if row["type"]=="timing":
            continue
        if row["type"]=="language":
            must(tag=="selection-step112","Unexpected language stage")
            insert(ordinary[name][row["bank"]],row["item"],language_item(row,book))
            continue
        must(row["type"]=="trial" and row["readout"]==name.split(".")[0],"Wrong development arm")
        ident = f"{row['facts']}/{row['delay']}/{row['interference']}"
        g = row["group"]
        insert(scores[tag,ident,name], (g,row["assignment"],row["query"]), compact(row,groups[g]))
    logs = list(iter_rows(folder/"milestones.jsonl"))
    must([m["step"] for m in logs]==[0,STEPS],"Wrong monitoring window")
    saved = read(folder/"validation.json")
    summary = {}
    total = sum(len(v) for v in scores.values())
    sizes = {}
    for tag,scope,receipt,subset in (("monitor-step0",MONITOR,logs[0]["monitor"],list(groups)[:16]),
                                    ("monitor-step112",MONITOR,logs[1]["monitor"],list(groups)[:16]),
                                    ("selection-step112",VALIDATION,saved["models"],list(groups)[16:])):
        sizes[tag] = 0
        must(set(receipt)==set(scope),"Unexpected task scope")
        for ident in scope:
            must(set(receipt[ident])==LABELS,"Wrong development roster")
            for name in LABELS:
                rows = scores.pop((tag,ident,name))
                must(set(rows)=={(g,a,q) for g in subset for a in (0,1) for q in range(int(ident[0]))},
                     "Missing or leaked development lane")
                cell = old.rebuild_cell(rows)
                same(receipt[ident][name],cell,"Development statistics")
                sizes[tag] += len(rows)
                if tag=="selection-step112":
                    summary[ident,name] = cell
    must(not scores and set(ordinary)==LABELS and set(saved["language"])==LABELS,"Development coverage")
    language = {k:rebuild_language(v) for k,v in ordinary.items()}
    same(saved["language"],language,"Language contrasts")
    return summary,language,saved,dict(native_rows=total,rows_by_tag=sizes,language_rows=len(language)*64)


def choose(summary,language):
    results = []
    for arm in ARMS:
        cells,ok = [],True
        lang = all(language[f"{arm}.{s}"]["pass"] for s in SEEDS)
        for seed in SEEDS:
            label = f"{arm}.{seed}"
            for ident in VALIDATION:
                n,d,_ = ident.split("/")
                c = summary[ident,label]
                flags = gate(c,summary[n+"/0/immediate",label],int(n),int(d))
                ok &= flags["pass"]
                cells.append(c)
        accuracy = [x["own_full"]["mean"] for x in cells]
        results.append(dict(arm=arm,language_pass=lang,dev_performance_pass=bool(ok),
                            minimum_joint=min(c["joint"]["mean"] for c in cells if c["joint"] is not None),
                            minimum_cell_accuracy=min(accuracy),mean_cell_accuracy=float(np.mean(accuracy)),
                            mean_cell_nll=float(np.mean([x["own_nll"]["mean"] for x in cells]))))
    tier = max((x["language_pass"],x["dev_performance_pass"]) for x in results)
    choices = [x for x in results if (x["language_pass"],x["dev_performance_pass"])==tier]
    floor = max(x["minimum_joint"] for x in choices)-1/32
    choices = [x for x in choices if x["minimum_joint"]+1e-12>=floor]
    cutoff = max(x["mean_cell_accuracy"] for x in choices)-1/48
    for x in results:
        x["competitive"] = x in choices and x["mean_cell_accuracy"]+1e-12>=cutoff
    return next(x for x in results if x["competitive"]), results


def audit(folder,panels):
    train, train_groups = load_book(panels,"train")
    dev, groups = load_book(panels,"dev")
    must(len(train_groups)==64 and len(groups)==32,"Registration sizes")
    config = read(folder/"optimizer_protocol.json")
    freeze = read(folder/"selection.json")
    must(config["weights"]==WEIGHTS and config["steps"]==STEPS and config["learning_rate"]==.03,
         "Altered registered optimizer")
    must(config["monitor_groups"]==list(groups)[:16] and config["selection_groups"]==list(groups)[16:],
         "Wrong monitoring/selection split")
    must(freeze["source_checkpoints"]==read(V22/"results/freeze.json")["checkpoints"],"Wrong source hashes")
    if not freeze["ready_for_seal"]:
        must(freeze["status"]=="BLOCKED","Unexpected incomplete status")
        return dict(status="blocked",common_step=freeze["common_step"])
    train_counts = training(folder,train)
    summary,language,saved,counts = development(folder,dev,groups)
    best,rows = choose(summary,language)
    same(saved["summaries"],rows,"Selection statistics")
    same(saved["selected"],best,"Selection winner")
    must(freeze["status"]=="SELECTED" and freeze["common_step"]==STEPS and freeze["selected_arm"]==best["arm"],
         "Selection checkpoint differs")
    must(freeze["development_gates_met"] == (best["language_pass"] and best["dev_performance_pass"]),
         "Incorrect development gate decision")
    must(set(freeze["all_checkpoints"])==LABELS and set(freeze["checkpoints"])=={"201","202"},"Checkpoint coverage")
    for label,item in freeze["all_checkpoints"].items():
        must(item["file"]==label+".pt" and len(item["sha256"])==64,"Checkpoint label/hash")
        if label.split(".")[0]==best["arm"]:
            same(item,freeze["checkpoints"][label.split(".")[1]],"Wrong winner hash")
    return dict(status="reproduced",training=train_counts,development=counts,selected_arm=best["arm"],
                development_gates_met=freeze["development_gates_met"],common_step=STEPS,
                scope="Replayed gate updates from recorded gradients, CE, joint and donor terms, ordinary target loss, "
                      "paired cells, gate ranking and checkpoint references. KL scalars, gradients and unrestricted "
                      "head quantities rely on forward and backward receipts.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--panels",type=Path,default=HERE/"panels")
    parser.add_argument("--out","--output",type=Path)
    args = parser.parse_args()
    result = audit(args.archive,args.panels)
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
    print(json.dumps(result,allow_nan=False))
