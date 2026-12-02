"""Conditional, bounded v1.9 bridge comparison. Only genuine packets and the query enter a graft forward."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SEEDS = (190601, 190602)
LAMBDAS = (.25, .5)
SIZES = {"train":16, "dev":12, "A":24, "B":24}
SPLICES = (7,14,21,28,34)
ARMS = ("direct","baseline")
CONTROLS = ("own","swapped","zero")
DELAYS = (2,8,32)
RANK, STEPS, LR = 4, 2, .01
PUB = "research/causal-v1-9"


class Deadline(RuntimeError):
    """An incomplete worker cannot produce a passing gate."""


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(obj,handle,indent=2,allow_nan=False)
        handle.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_bytes(path, commit, repo_path):
    check(re.fullmatch("[0-9a-f]{40}",commit or "") is not None, "Require full frozen commit")
    args = ["git","-C",str(HERE),"show",commit+":"+repo_path]
    original = subprocess.check_output(args)
    check(path.read_bytes() == original, f"Receipt differs from commit: {repo_path}")
    subprocess.run(["git","-C",str(HERE),"merge-base","--is-ancestor",commit,"HEAD"],check=True)
    return read(path)


def require_teacher(competence, interface):
    check(competence.get("status") == "PASS" and all(competence.get("tasks",{}).get(t,{}).get("pass") is True
          for t in ("single","crossed")), "Both intact teacher gates must pass")
    selected = interface.get("selected")
    check(interface.get("status") == "PASS" and isinstance(selected,dict), "Teacher intervention did not qualify")
    layers, width = selected["layers"], selected["width"]
    check(0 < len(layers) == len(set(layers)) and all(x in SPLICES for x in layers), "Invalid selected splice set")
    check(width in (1,2) and selected["vectors"] == width*len(layers), "Invalid selected query positions")
    return {"layers":list(layers),"width":width}


class Records:
    def __init__(self, dest, seconds):
        self.started = time.monotonic()
        self.seconds = seconds
        self.dest = dest
        self.work = defaultdict(int)
        self.raw = (dest/"predictions.jsonl").open("x",encoding="utf8",newline="\n")
        self.peak_bytes = 0

    def count(self, label, lengths):
        if time.monotonic() - self.started >= self.seconds-5:
            raise Deadline("Stage budget reached")
        self.work["forwards"] += 1
        self.work["lanes"] += len(lengths)
        self.work["token_positions"] += sum(lengths)
        self.work[label+"_forwards"] += 1
        self.sample()

    def sample(self):
        import psutil
        m = psutil.Process().memory_info()
        self.peak_bytes = max(self.peak_bytes, int(getattr(m,"peak_wset",m.rss)))

    def emit(self, row):
        self.raw.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        self.raw.flush()

    def close(self):
        self.sample()
        self.raw.close()
        save(self.dest/"resources.json", {"wall_seconds":time.monotonic()-self.started,"limit_seconds":self.seconds,
                                        "peak_bytes":self.peak_bytes,"counts":dict(self.work),"cpu_threads":torch.get_num_threads()})


class Adapter(nn.Module):
    """One learned rank-four map shared across selected layers and positions."""
    def __init__(self,width,arm):
        super().__init__()
        check(arm in ARMS and width >= RANK, "Unknown bridge or width")
        self.arm = arm
        self.down = nn.Linear(2*width,RANK,bias=False)
        self.up = nn.Linear(RANK,width,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, bank, hidden):
        bank_mean = bank.mean(1).unsqueeze(1).expand_as(hidden)
        if self.arm == "baseline":
            bank_mean = torch.tanh(hidden.float())
        return self.up(torch.tanh(self.down(torch.cat((bank_mean, hidden.float()),-1))))


class Runtime:
    def __init__(self, base, web, interface, records, head_context):
        check(not any(p.requires_grad for p in web.parameters()), "Base and historical graft must be frozen")
        self.base, self.web, self.interface = base,web,interface
        self.records, self.head_context = records,head_context
        self.width = int(web.initial_packets.shape[-1])
        self.zero = torch.zeros_like(web.initial_packets.detach()).cpu()
        self.bank_bytes = self.zero.numel()*self.zero.element_size()

    def run(self, requests, kind, adapter=None):
        """Group matching lengths. Metadata and targets never cross this method's interface."""
        buckets = defaultdict(list)
        for i,(ids,bank) in enumerate(requests):
            check(len(ids)>0, "Empty input")
            buckets[len(ids)].append((i,ids,bank))
        outputs = [None]*len(requests)
        for length, batch in buckets.items():
            for start in range(0,len(batch),8):
                lanes = batch[start:start+8]
                tokens = torch.tensor([v[1] for v in lanes],dtype=torch.long)
                self.records.count(kind,[length]*len(lanes))
                if kind == "teacher":
                    check(adapter is None and all(v[2] is None for v in lanes), "Teacher has no bank")
                    with torch.no_grad(), self.head_context(self.base):
                        output = self.base(input_ids=tokens,use_cache=False).logits[:,-1].float()
                else:
                    check(kind in ("store","query"), "Unknown forward kind")
                    state = torch.stack([v[2] if v[2] is not None else self.web.initial_packets.detach().cpu() for v in lanes])
                    output = self.graft(tokens,state,kind,adapter)
                for (index,_,_),value in zip(lanes,output,strict=True):
                    outputs[index] = value
        return outputs

    def graft(self,tokens,bank,kind,adapter):
        old_state,old_metrics = self.web.packet_state,self.web.last_metrics
        handles = []
        def inject(_module,_args,outputs):
            stream, packets, weights = outputs
            width = self.interface["width"]
            check(stream.shape[1] >= width, "Query too short for selected interface")
            prefix, tail = stream[:,:-width],stream[:,-width:]
            added = adapter(bank.to(tail.device),tail)
            return torch.cat((prefix,tail+added.to(tail.dtype)),dim=1),packets,weights
        try:
            self.web.packet_state = bank
            if adapter is not None:
                check(kind == "query", "Bridge is query-only")
                for layer in self.interface["layers"]:
                    handles.append(self.web.splices[SPLICES.index(layer)].register_forward_hook(inject))
            # The legacy helper shortens only the final layer, after all five splice terminals.
            with self.head_context(self.base):
                logits = self.web(tokens)
            if kind == "store":
                return self.web.packet_state.detach().cpu().clone()
            return logits[:,-1].float()
        finally:
            for handle in handles:
                handle.remove()
            self.web.packet_state,self.web.last_metrics = old_state,old_metrics


def panel(folder, split, pins):
    path = folder/(split+".json")
    check(digest(path) == pins[path.name], "Panel digest")
    book = read(path)
    check(book["split"] == split and len(book["groups"]) == SIZES[split] and
          [g["group"] for g in book["groups"]] == list(range(SIZES[split])), "Invalid registered panel")
    return book


def endpoint_rows(groups, task):
    for g in groups:
        for assignment in (0,1):
            for q in ((0,) if task == "single" else (0,1)):
                yield g, assignment, q


def states(rt,groups,task):
    meta = [(g,a) for g in groups for a in (0,1)]
    with torch.no_grad():
        values = rt.run([(g["storage"][str(a)][task],None) for g,a in meta],"store")
    return {(g["group"],a):v for (g,a),v in zip(meta,values,strict=True)}


def updated(rt,groups,banks,chunks):
    meta = [(g,a) for g in groups for a in (0,1)]
    incoming = [(chunks[g["group"]],banks[g["group"],a]) for g,a in meta]
    with torch.no_grad():
        values = rt.run(incoming,"store")
    return {(g["group"],a):v for (g,a),v in zip(meta,values,strict=True)}


def teacher_scores(rt,rows,task,intervening):
    requests = []
    for g,a,q in rows:
        ids = list(g["storage"][str(a)][task])
        for chunk in intervening.get(g["group"],[]):
            ids.extend(chunk)
        requests.append((ids+list(g["questions"][q]),None))
    return rt.run(requests,"teacher")


def logits_for(rt,rows,banks,control,adapter):
    requests = []
    for g,a,q in rows:
        if control == "zero":
            bank = rt.zero
        else:
            check(control in ("own","swapped"), "Unknown bank control")
            bank = banks[g["group"],a if control == "own" else 1-a]
        requests.append((g["questions"][q],bank))
    return rt.run(requests,"query",adapter)


def kl(ref,logits):
    return F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(ref.detach(),dim=-1),reduction="sum")


def group_loss(own,donor,teacher,rows,lam):
    check(len(own)==len(donor)==len(teacher)==len(rows)>0,"Paired optimizer inputs")
    loss = []
    for z,d,t,(g,a,q) in zip(own,donor,teacher,rows,strict=True):
        y,foil = g["values"][q^a],g["values"][1^(q^a)]
        m, md = z[y]-z[foil], d[y]-d[foil]
        loss.append(-z.log_softmax(-1)[y] + lam*kl(t,z) + .25*F.relu(1.0-(m-md)))
    return torch.stack(loss).mean()


def scores(z,g,a,q):
    z = z.detach().float()
    y,f = g["values"][q^a],g["values"][1^(q^a)]
    candidates = g["candidates"]
    cand = z[candidates]
    winner, restricted = int(z.argmax()),candidates[int(cand.argmax())]
    result = {"winner":winner,"restricted_winner":restricted,"target":y,"foil":f,
              "candidate_tokens":candidates,"candidate_logits":cand.tolist(),"target_nll":float(torch.logsumexp(z,0)-z[y]),
              "margin":float(z[y]-z[f]),"fixed_margin":float(z[g["values"][0]]-z[g["values"][1]]),
              "full":int(winner==y),"restricted":int(restricted==y)}
    return result


def paired(values):
    x = np.asarray(values,dtype=np.float64)
    check(x.ndim==1 and len(x)>0 and np.isfinite(x).all(),"Need finite group measures")
    samples = np.random.default_rng(190901).integers(0,len(x),size=(10000,len(x)))
    return {"mean":float(np.mean(x)), "ci95":np.quantile(x[samples].mean(1),[.025,.975]).tolist()}


def cond_rate(groups):
    """Cluster-resample numerator and denominator together, excluding zero-denominator draws."""
    v = np.asarray(groups,dtype=float)
    if v[:,1].sum()==0:
        return {"mean":None,"ci95":None,"trials":0}
    ix = np.random.default_rng(190901).integers(0,len(v),size=(10000,len(v)))
    draw = v[ix].sum(1)
    valid = draw[:,1]>0
    return {"mean":float(v[:,0].sum()/v[:,1].sum()),"ci95":np.quantile(draw[valid,0]/draw[valid,1],[.025,.975]).tolist(),
            "trials":int(v[:,1].sum())}


def evaluate(rt,groups,task,scope,banks,history,models):
    rows = list(endpoint_rows(groups,task))
    with torch.no_grad():
        teacher = [scores(z,*r) for z,r in zip(teacher_scores(rt,rows,task,history),rows,strict=True)]
        for (g,a,q),value in zip(rows,teacher,strict=True):
            rt.records.emit({**scope,"task":task,"arm":"teacher","group":g["group"],"assignment":a,"q":q,**value})
        reports = {}
        for key,adapter in models.items():
            if adapter is not None:
                adapter.eval()
            arms = {}
            for name in CONTROLS:
                pred = logits_for(rt,rows,banks,name,adapter)
                arms[name] = [scores(z,*r) for z,r in zip(pred,rows,strict=True)]
                for (g,a,q),value in zip(rows,arms[name],strict=True):
                    rt.records.emit({**scope,"task":task,"arm":key,"bank":name,"group":g["group"],"assignment":a,"q":q,**value})
            reports[key] = assess(rows,arms,teacher,task)
    return reports


def assess(rows,arms,teacher,task):
    by_group = defaultdict(list)
    for i,(g,_,_) in enumerate(rows):
        by_group[g["group"]].append(i)
    groups = sorted(by_group)
    def aggregate(key,metric):
        vals = teacher if key=="teacher" else arms[key]
        return np.asarray([np.mean([vals[i][metric] for i in by_group[g]]) for g in groups])
    own_full = aggregate("own","full")
    own_restricted = aggregate("own","restricted")
    intact = paired(aggregate("teacher","full"))
    gains = {}
    for control in ("swapped","zero"):
        for name in ("full","restricted"):
            gains[control+"_"+name] = paired(aggregate("own",name)-aggregate(control,name))
    margin = paired(aggregate("own","margin")-aggregate("swapped","margin"))
    pass_basic = (intact["mean"]>=.80 and own_full.mean()>=.25 and own_restricted.mean()>=.50 and
                  margin["ci95"][0]>0 and all(x["ci95"][0]>0 for x in gains.values()))
    report = {"teacher":intact,"own_full":paired(own_full),"own_restricted":paired(own_restricted),
              "paired_gains":gains,"own_minus_swapped_margin":margin,"mean_own_nll":float(aggregate("own","target_nll").mean()),
              "group_full":own_full.tolist(),"group_restricted":own_restricted.tolist(),"pass":bool(pass_basic)}
    if task=="crossed":
        contrasts = []
        qualified = []
        for group in groups:
            ids = by_group[group]
            lookup = {(rows[i][1],rows[i][2]):arms["own"][i]["fixed_margin"] for i in ids}
            check(len(lookup)==4, "Missing crossed assignment")
            contrasts.append((lookup[0,0]-lookup[1,0]-lookup[0,1]+lookup[1,1])/4)
            qualified.append((sum(teacher[i]["full"] and arms["own"][i]["full"] for i in ids),
                              sum(teacher[i]["full"] for i in ids)))
        report["D"] = paired(contrasts)
        report["own_full_given_teacher_correct"] = cond_rate(qualified)
        rate = report["own_full_given_teacher_correct"]["mean"]
        report["pass"] &= bool(rate is not None and rate>=.80 and report["D"]["ci95"][0]>0)
    return report


def language_score(rt,language,models,scope):
    ids = [v["tokens"][:-1] for v in language]
    targets = [v["tokens"][-1] for v in language]
    with torch.no_grad():
        teacher = rt.run([(s,None) for s in ids],"teacher")
        baseline = [-t.log_softmax(0)[y].item() for t,y in zip(teacher,targets,strict=True)]
        main = {}
        for key,adapter in models.items():
            z = rt.run([(s,rt.zero) for s in ids],"query",adapter)
            nll = [-x.log_softmax(0)[y].item() for x,y in zip(z,targets,strict=True)]
            delta = [n-b for n,b in zip(nll,baseline,strict=True)]
            ci = paired(delta)
            main[key] = {**ci,"pass":bool(ci["ci95"][1] <= .25)}
            for i,(b,n) in enumerate(zip(baseline,nll,strict=True)):
                rt.records.emit({**scope,"task":"language","arm":key,"item":language[i]["trial_id"],"baseline_nll":b,"nll":n})
    return main


def train_candidate(rt,book,language,arm,seed,lam):
    check(book["split"]=="train","Only train data may reach optimizer")
    torch.manual_seed(seed)
    adapter = Adapter(rt.width,arm)
    opt = torch.optim.Adam(adapter.parameters(),lr=LR)
    order = np.random.default_rng(seed).permutation(len(book["groups"]))
    logs = []
    for step in range(STEPS):
        # Two distinct training groups per update, the same order for both arms and lambdas.
        groups = [book["groups"][int(i)] for i in order[2*step:2*step+2]]
        rows = list(endpoint_rows(groups,"single"))
        banks = states(rt,groups,"single")
        with torch.no_grad():
            teacher = teacher_scores(rt,rows,"single",{})
            l_ids = [item["tokens"][:-1] for item in language[2*step:2*step+2]]
            check(len(l_ids)==2,"Expected four ordinary training prompts")
            lang_teacher = rt.run([(ids,None) for ids in l_ids],"teacher")
        opt.zero_grad(set_to_none=True)
        own = logits_for(rt,rows,banks,"own",adapter)
        donor = logits_for(rt,rows,banks,"swapped",adapter)
        students = rt.run([(ids,rt.zero) for ids in l_ids],"query",adapter)
        preservation = torch.stack([kl(t,z) for t,z in zip(lang_teacher,students,strict=True)]).mean()
        loss = group_loss(own,donor,teacher,rows,lam) + .5*preservation
        check(bool(torch.isfinite(loss)), "Nonfinite training objective")
        loss.backward()
        check(all(w.grad is not None and torch.isfinite(w.grad).all() for w in adapter.parameters()),"Invalid gradients")
        opt.step()
        logs.append({"step":step,"loss":float(loss.detach()),"groups":[x["group"] for x in groups]})
    return adapter.eval(),logs


def train_bridge(rt,train,dev,lang_train,lang_dev,teacher_pin,pins):
    check(train["split"]=="train" and dev["split"]=="dev","Development split mismatch")
    train_ids = {v for g in train["groups"] for v in g["values"]}
    dev_ids = {v for g in dev["groups"] for v in g["values"]}
    check(train_ids.isdisjoint(dev_ids),"Development value leakage")
    dest = rt.records.dest
    bank = states(rt,dev["groups"],"single")
    fitted = {}
    raw_training = []
    for arm in ARMS:
        for seed in SEEDS:
            for lam in LAMBDAS:
                key = f"{arm}_{seed}_{lam}"
                module,losses = train_candidate(rt,train,lang_train,arm,seed,lam)
                fitted[key] = module
                raw_training.append({"name":key,"num_parameters":sum(p.numel() for p in module.parameters()),"steps":losses})
                rt.records.emit({"task":"training","candidate":key,"steps":losses})
    summary = evaluate(rt,dev["groups"],"single",{"split":"dev","endpoint":"immediate"},bank,{},{"original":None,**fitted})
    selected = {}
    for arm in ARMS:
        selected[arm] = min(LAMBDAS,key=lambda lam:np.mean([summary[f"{arm}_{s}_{lam}"]["mean_own_nll"] for s in SEEDS]))
    chosen = {}
    checkpoint = {}
    for arm,lam in selected.items():
        for seed in SEEDS:
            key = f"{arm}_{seed}_{lam}"
            name = f"{arm}_{seed}"
            chosen[name] = fitted[key]
            out = dest/(name+".pt")
            torch.save(chosen[name].state_dict(),out)
            checkpoint[name] = {"file":out.name,"sha256":digest(out),"lambda":lam,
                                "num_parameters":sum(p.numel() for p in chosen[name].parameters())}
    language = language_score(rt,lang_dev,{"original":None,**chosen},{"split":"dev"})
    passed = all(summary[f"direct_{s}_{selected['direct']}"]["pass"] and language[f"direct_{s}"]["pass"] for s in SEEDS)
    return {"status":"PASS" if passed else "HOLD","reason":"development_native_language_conjunction",
            "teacher_commit":teacher_pin,"panel_sha256":pins,"seeds":list(SEEDS),"interface":rt.interface,
            "persistent_bytes":rt.bank_bytes,"fitted":checkpoint,"validation":summary,"language":language,
            "training":raw_training,"selected_lambda":selected}


def retention(current,immediate):
    out = {}
    for key in ("group_full","group_restricted"):
        now,first = np.asarray(current[key]),np.asarray(immediate[key])
        check(now.shape==first.shape,"Retention context mismatch")
        stat = paired(now-.8*first)
        out[key] = {**stat,"pass":bool(first.mean()>0 and stat["ci95"][0]>=0)}
    return out


def qualify_bridge(rt,pins,panel_dir,selection,selection_dir,language):
    check(selection["status"]=="PASS" and selection["seeds"]==list(SEEDS) and
          selection["interface"]==rt.interface and selection["panel_sha256"]==pins,"Invalid frozen selection")
    models = {"original":None}
    for arm in ARMS:
        for seed in SEEDS:
            name=f"{arm}_{seed}"
            c=selection["fitted"][name]
            check(c["file"]==name+".pt", "Unrecognized checkpoint")
            path=selection_dir/c["file"]
            check(digest(path)==c["sha256"],"Private candidate hash mismatch")
            model=Adapter(rt.width,arm)
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
            models[name]=model.eval()
    # Every comparator and both fitted seeds see identical streams. Complete both immediate panels
    # before opening delay endpoints; unopened endpoints receive explicit BLOCKED status.
    result={}
    books={}
    banks={}
    for split in ("A","B"):
        book=panel(panel_dir,split,pins)
        books[split]=book
        imm={}
        for task in ("single","crossed"):
            state=states(rt,book["groups"],task)
            if task=="crossed":
                banks[split]=state
            imm[task]=evaluate(rt,book["groups"],task,{"split":split,"endpoint":"immediate"},state,{},models)
        result[split]={"immediate":imm}
        save(rt.records.dest/(split+"_immediate.json"),imm)
    lang=language_score(rt,language,models,{"split":"held_out"})
    def passes(split):
        return all(result[split]["immediate"][task][f"direct_{seed}"]["pass"] and lang[f"direct_{seed}"]["pass"]
                   for task in ("single","crossed") for seed in SEEDS)
    initial_pass=all(passes(split) for split in books)
    all_delays=True
    for split,book in books.items():
        outcomes={}
        result[split]["delays"]=outcomes
        if not initial_pass:
            for d in DELAYS:
                for arm in ("unrelated","competing"):
                    outcomes[f"{d}/{arm}"]={"status":"BLOCKED","reason":"immediate or language prerequisite failed"}
            continue
        groups=book["groups"]
        current=banks[split]
        history={g["group"]:[] for g in groups}
        for step in range(1,max(DELAYS)+1):
            prev=current
            ordinary={g["group"]:g["unrelated"][step-1] for g in groups}
            current=updated(rt,groups,prev,ordinary)
            for label in (("unrelated","competing") if step in DELAYS else ()):
                chunk=ordinary if label=="unrelated" else {g["group"]:g["competing"][str(step)] for g in groups}
                fork=current if label=="unrelated" else updated(rt,groups,prev,chunk)
                paths={g:ids+[chunk[g]] for g,ids in history.items()}
                key=f"{step}/{label}"
                score=evaluate(rt,groups,"crossed",{"split":split,"endpoint":key},fork,paths,models)
                for name,cell in score.items():
                    cell["retention"]=retention(cell,result[split]["immediate"]["crossed"][name])
                passed=all(score[f"direct_{s}"]["pass"] and all(x["pass"] for x in score[f"direct_{s}"]["retention"].values())
                           for s in SEEDS)
                all_delays &= passed
                outcomes[key]={"status":"PASS" if passed else "FAIL","scores":score}
                save(rt.records.dest/f"{split}_{step}_{label}.json",outcomes[key])
            for g in groups:
                i=g["group"]
                history[i].append(ordinary[i])
    return {"status":"PASS" if initial_pass and all_delays else "HOLD","panels":result,"language":lang,
            "persistent_bytes":rt.bank_bytes,"stop":"human_review"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("bridge","seal"),required=True)
    for name in ("model","ggml-lib","surgery-dir","adapter","panels","dest","teacher-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--teacher-commit",required=True)
    parser.add_argument("--selection-dir",type=Path)
    parser.add_argument("--selection-commit")
    args=parser.parse_args()
    check(args.dest.is_dir() and not any(p.name!="run.log" for p in args.dest.iterdir()),
          "A fresh supervisor-created destination is required")
    torch.set_num_threads(min(8,int(os.environ.get("OMP_NUM_THREADS",8))))
    hard=1800 if args.stage=="bridge" else 2400
    limit=min(hard,int(os.environ.get("V19_SOFT_SECONDS",hard)))
    records=Records(args.dest,limit)
    try:
        decision=frozen_bytes(args.teacher_dir/"decision.json",args.teacher_commit,PUB+"/diagnostic/decision.json")
        check(decision.get("status")=="INTERFACE_QUALIFIED","Teacher development gate closed")
        competence=frozen_bytes(args.teacher_dir/"competence.json",args.teacher_commit,PUB+"/diagnostic/competence.json")
        teacher=frozen_bytes(args.teacher_dir/"teacher_summary.json",args.teacher_commit,PUB+"/diagnostic/teacher_summary.json")
        spec=require_teacher(competence,teacher)
        check(decision["selected"]==teacher["selected"],"Interface receipts disagree")
        pins=frozen_bytes(args.panels/"sha256.json",args.teacher_commit,PUB+"/panels/sha256.json")
        selection=None
        if args.stage=="seal":
            check(args.selection_dir is not None and args.selection_commit != args.teacher_commit,"Missing independent selection commit")
            selection=frozen_bytes(args.selection_dir/"selection.json",args.selection_commit,PUB+"/bridge/selection.json")
            subprocess.run(["git","-C",str(HERE),"merge-base","--is-ancestor",args.teacher_commit,args.selection_commit],check=True)
            check(selection.get("status")=="PASS" and selection["teacher_commit"]==args.teacher_commit,"Development freeze gate closed")
        sys.path.insert(0,str(HERE.parent/"observability-v1-8"))
        import campaign
        import packet_obs
        base,web=campaign.load_runtime(args)
        rt=Runtime(base,web,spec,records,packet_obs.last_position)
        language=read(HERE.parents[1]/"evidence/qualification_v1_2/panels.json")["language"]
        if args.stage=="bridge":
            outcome=train_bridge(rt,panel(args.panels,"train",pins),panel(args.panels,"dev",pins),
                                 language[:4],language[4:8],args.teacher_commit,pins)
            save(args.dest/"selection.json",outcome)
        else:
            outcome=qualify_bridge(rt,pins,args.panels,selection,args.selection_dir,language[8:16])
            save(args.dest/"qualification.json",outcome)
        receipt={"status":outcome["status"], "stage":args.stage,"teacher_commit":args.teacher_commit,
                 "selection_commit":args.selection_commit}
    except Deadline:
        receipt={"status":"BLOCKED","stage":args.stage,"reason":"registered_time_budget"}
    finally:
        records.close()
    save(args.dest/"decision.json",receipt)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
