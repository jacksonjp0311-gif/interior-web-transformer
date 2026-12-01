"""Freeze qualification inputs. No model forward or optimizer."""

import argparse
import ast
from collections import Counter
from hashlib import file_digest, sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import random
import re
import subprocess


HERE = Path(__file__).resolve().parent
SEEDS = {"A": 20270211, "B": 20270212}
UNSEEN = {"A": 4096, "B": 4128}
GGUF = "671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7"
UPSTREAM = "1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb"
SOURCE_SHA = "c53c345895a1c153df5461a5f4a812f507d4f7f3894b391028e3a467e3fe6bf3"
TEXT = {
    "A": ["The red cup sat on the shelf.", "A small bird flew past the gate.",
          "My blue coat hung by the door.", "The warm bread cooled on the table.",
          "Fresh rain fell softly on our roof.", "Our old clock rang twice at noon.",
          "Her green pen rolled off the desk.", "One quiet boat crossed the still lake."],
    "B": ["The gray cat slept near the stove.", "A soft bell rang across the field.",
          "His clean shirt dried in the sun.", "The cool wind blew across the yard.",
          "Their small dog waited by the wall.", "A tall tree stood beside the road.",
          "We left fresh fruit on the bench.", "Two black birds sat on that branch."],
}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exclusions(evidence, surgery_path, probe_path):
    old = evidence/"matched"
    receipt = json.loads((old/"inputs-receipt.json").read_bytes())
    expected = receipt["prior_file_sha256"]
    require(digest(surgery_path) == expected["surgery"] and digest(probe_path) == expected["probe_manifest"],
            "Historical stream generator or classifier input manifest differs")
    historical = load_file("frozen_matched_preparer", old/"prepare_manifest.py")
    copy_stream = load_file("frozen_surgery_module", surgery_path).copy_stream
    sources = {k:historical.stream_histories(copy_stream, v) for k,v in historical.STREAMS.items()}
    for key, filename in (("native_detached","recall-detached.jsonl"),("native_crossgrad","recall-crossgrad.jsonl")):
        path = evidence/filename
        require(digest(path) == expected[key], "Historical native panel differs")
        sources[key] = [(r["cue_id"],tuple(r["filler_ids"])) for r in jsonl(path)]
    probe = jsonl(probe_path)
    for split in ("train","test"):
        sources["probe_"+split] = [(r["cue_id"],tuple(r["filler_ids"])) for r in probe if r["split"] == split]
    old_sets = {k:historical.prior_sets(rows)["filler_triples"] for k,rows in sources.items()}
    banned = set.union(*old_sets.values())
    require(len(banned) == receipt["excluded_unique_triples"], "Historical synthetic exclusion count differs")
    matched_path = old/"inputs.jsonl"
    require(digest(matched_path) == receipt["inputs_sha256"], "Earlier matched inputs differ")
    matched = [(r["cue_id"],tuple(r["filler_ids"])) for r in jsonl(matched_path)]
    extra = historical.prior_sets(matched)["filler_triples"]
    banned |= extra
    odd = sorted(t for t in banned if all(n in range(33,64,2) for n in t))
    return dict(source_sha256={**expected,"matched_inputs":digest(matched_path)},
                prior_source_triples={**{k:len(s) for k,s in old_sets.items()},"matched":len(extra)},
                unique_historical_triples=len(banned), excluded_odd_triples=[list(t) for t in odd])


def previous_domains(evidence):
    paths = ("unseen_v1/inputs.jsonl", "diagnostic_v1_1/inputs.jsonl", "diagnostic_v1_1/references.jsonl")
    used = set(range(64))
    hashes = {}
    for name in paths:
        path = evidence/name
        hashes[name] = digest(path)
        for r in jsonl(path):
            used.add(r["cue_id"])
            for field in ("history","query","delay","delay1","delay2"):
                used.update(r.get(field,[]))
    current = set(range(4096,4160)) | set(range(8193,9729))
    require(not used & current, "Current novel candidate or neutral appeared in prior studies")
    return dict(input_sha256=hashes, historical_ids_covered=len(used), novel_candidate_and_neutral_overlap=0)


def memory_panels(excluded):
    keyed, refs, positive = [], [], []
    odd = tuple(range(33,64,2))
    used = {tuple(v) for v in excluded}
    for i,(rep,seed) in enumerate(SEEDS.items()):
        rng = random.Random(seed)
        offsets = rng.sample(range(32),32)
        neutrals = rng.sample(range(8193+256*i,8449+256*i),64)
        ref_neutrals = rng.sample(range(8705+256*i,8961+256*i),6)
        for j in range(16):
            ctx = i*16+j
            a,b,c,d = neutrals[4*j:4*j+4]
            for domain,start in (("familiar",0),("unseen",UNSEEN[rep])):
                for lane in range(2):
                    tid = len(keyed)
                    cue = start + offsets[j*2+lane]
                    keyed.append(dict(trial_id=tid,replicate=rep,context_id=ctx,domain=domain,lane=lane,
                                      cue_id=cue,donor_trial_id=tid^1,history=[a,100,cue,b],
                                      delay=[c,d],query=[100]))
        for j in range(3):
            a,b = ref_neutrals[2*j:2*j+2]
            for domain,start in (("familiar",0),("unseen",UNSEEN[rep])):
                for cue in range(start,start+32):
                    refs.append(dict(replicate=rep,domain=domain,ref_id=3*i+j,
                                     role="calibration" if j==2 else "prototype",cue_id=cue,history=[a,100,cue,b]))
        control = random.Random(seed+10_000)
        order = control.sample(range(32),32)
        allowed = [t for t in product(odd,repeat=3) if t not in used]
        for j,t in enumerate(control.sample(allowed,16)):
            used.add(t)
            query = [control.choice(odd)]
            for lane in range(2):
                tid, cue = len(positive),order[2*j+lane]
                positive.append(dict(trial_id=tid,replicate=rep,context_id=16*i+j,domain="familiar",lane=lane,
                                     cue_id=cue,donor_trial_id=tid^1,history=[cue,*t],query=query))
    return keyed,refs,positive


def mqar_base(facts,seed):
    """One-pass MQAR with the upstream RandomState draw order; input/label rows are aligned."""
    import numpy as np
    random_state = np.random.RandomState(seed)
    keys = [random_state.choice(range(1,32),facts,replace=False) for _ in range(4)]
    vals = [random_state.choice(range(32,64),facts,replace=False) for _ in range(4)]
    slots = 8-facts
    weights = 0.01 * np.arange(1,slots+1)**(0.01-1)
    result = []
    for k,v in zip(keys,vals):
        choices = random_state.choice(slots,facts,p=weights/weights.sum(),replace=False)
        x,y = [0]*16,[-100]*16
        for index,(key,value,where) in enumerate(zip(k,v,choices)):
            x[2*index:2*index+2] = [int(key),int(value)]
            position = 2*facts+2*int(where)
            x[position],y[position] = int(key),int(value)
        result.append((x,y))
    return result


def official_function(path):
    """Use just the pinned upstream function and a result container for parity checking."""
    import numpy as np
    import torch
    data = path.read_bytes()
    require(sha256(data).hexdigest() == SOURCE_SHA, "Pinned upstream MQAR source differs")
    definition, = (x for x in ast.parse(data).body if isinstance(x,ast.FunctionDef) and x.name=="multiquery_ar")
    scope = dict(np=np,torch=torch,DataSegment=lambda x,y,**kwargs:(x.tolist(), y.tolist()))
    exec(compile(ast.Module(body=[definition],type_ignores=[]), "pinned_mqar_function", "exec"),scope)
    return scope["multiquery_ar"]


def make_mqar(upstream):
    rows = []
    for i,(rep,seed) in enumerate(SEEDS.items()):
        delay = random.Random(seed+20_000).sample(range(9217+256*i,9473+256*i),16)
        for facts in (2,4):
            group_seed = seed+100*facts
            generated = mqar_base(facts,group_seed)
            x,y = upstream(vocab_size=64,num_examples=4,input_seq_len=16,seed=group_seed,
                           num_kv_pairs=facts,power_a=.01,num_passes=1,random_non_queries=False)
            require(generated == list(zip(x,y)), "Upstream input or label parity failed")
            for inputs,labels in generated:
                tid = len(rows)
                j=tid%8
                rows.append(dict(trial_id=tid,replicate=rep,fact_count=facts,context_id=tid,inputs=inputs,
                                 labels=labels,prefix_len=2*facts,delay=delay[2*j:2*j+2],donor_trial_id=tid^1))
    return rows


def make_language(exe,model):
    require(digest(model) == GGUF, "The local GGUF differs from the frozen checkpoint")
    rows = []
    for rep,sentences in TEXT.items():
        for sentence in sentences:
            result = subprocess.check_output([str(exe),"-m",str(model),"-p",sentence,"--no-bos","--no-parse-special",
                                              "--no-escape","--log-disable"],stderr=subprocess.PIPE)
            pieces = [re.fullmatch(rb"\s*(\d+) -> '(.*)'",line) for line in result.splitlines()]
            require(len(pieces)==8 and all(pieces), "Expected eight printed vocabulary pieces")
            require(b"".join(piece[2] for piece in pieces) == sentence.encode("utf-8"), "UTF-8 roundtrip failed")
            ids = [int(p[1]) for p in pieces]
            tid = len(rows)
            rows.append(dict(trial_id=tid,replicate=rep,text=sentence,tokens=ids,split=4,donor_trial_id=tid^1))
    return rows


def validate(p):
    tables = (("keyed",128),("references",384),("positive",64),("mqar",16),("language",16))
    for name,n in tables:
        rows=p[name]
        require(len(rows)==n and Counter(r["replicate"] for r in rows)=={"A":n//2,"B":n//2}, "Panel size: "+name)
        if name!="references":
            for i,r in enumerate(rows):
                require(r["trial_id"]==i and r["donor_trial_id"]==i^1 and rows[i^1]["replicate"]==r["replicate"],
                        "Reciprocal donor: "+name)
    banned={tuple(t) for t in p["metadata"]["positive_exclusions"]["excluded_odd_triples"]}
    control_contexts=set()
    for j in range(0,64,2):
        a,b=p["positive"][j:j+2]
        t=tuple(a["history"][1:])
        require(len(t)==3 and t not in banned|control_contexts and b["history"][1:]==list(t)
                and a["query"]==b["query"] and len(a["query"])==1 and all(x in range(33,64,2) for x in (*t,*a["query"]))
                and all(r["cue_id"]==r["history"][0] for r in (a,b)),"Historical positive-control freshness")
        control_contexts.add(t)
    for i,rep in enumerate(SEEDS):
        ev=set()
        for ctx in range(16*i,16*i+16):
            rows=p["keyed"][4*ctx:4*ctx+4]
            common=set()
            offsets=[]
            for j,r in enumerate(rows):
                cue=r["cue_id"]; h=r["history"]; d=r["delay"]
                require(r["replicate"]==rep and r["context_id"]==ctx and r["domain"]==("familiar","unseen")[j//2]
                        and r["lane"]==j%2 and len(h)==4 and h[1:3]==[100,cue] and r["query"]==[100]
                        and len(d)==2,"Keyed grammar or ID")
                offsets.append(cue-(0 if j<2 else UNSEEN[rep]))
                common.add((h[0],h[3],*d))
            require(len(common)==1 and offsets[:2]==offsets[2:] and offsets[0]!=offsets[1], "Unmatched streams")
            ns=next(iter(common))
            require(len(set(ns))==4 and not ev.intersection(ns) and all(x in range(8193+256*i,8449+256*i) for x in ns),
                    "Unexpected evaluation neutrals")
            ev.update(ns)
        for domain,start in (("familiar",0),("unseen",UNSEEN[rep])):
            require(sorted(r["cue_id"] for r in p["keyed"] if r["domain"]==domain and r["replicate"]==rep)
                    ==list(range(start,start+32)),"Candidate balance")
        require(sorted(r["cue_id"] for r in p["positive"] if r["replicate"]==rep)==list(range(32)),"Control balance")
        ref_used=set()
        for j in range(3):
            group=p["references"][(3*i+j)*64:(3*i+j+1)*64]
            labels=[(r["replicate"],r["domain"],r["cue_id"],r["ref_id"],r["role"]) for r in group]
            expected=[(rep,dom,c,3*i+j,"calibration" if j==2 else "prototype") for dom,c0 in
                      (("familiar",0),("unseen",UNSEEN[rep])) for c in range(c0,c0+32)]
            require(labels==expected and all(len(r["history"])==4 and r["history"][1:3]==[100,r["cue_id"]] for r in group),
                    "Reference labels")
            sides={(r["history"][0],r["history"][3]) for r in group}
            require(len(sides)==1,"Reference context depends on label")
            ns=next(iter(sides))
            require(ns[0]!=ns[1] and not ref_used.intersection(ns) and all(x in range(8705+256*i,8961+256*i) for x in ns),
                    "Reference leakage")
            ref_used.update(ns)
    for r in p["mqar"]:
        n=r["fact_count"]; seq=r["inputs"]; y=r["labels"]; prefix=r["prefix_len"]
        require(n in (2,4) and prefix==2*n and len(seq)==len(y)==16,"MQAR shape")
        facts=dict(zip(seq[:prefix:2],seq[1:prefix:2]))
        require(len(facts)==len(set(facts.values()))==n and all(k in range(1,32) and v in range(32,64) for k,v in facts.items()),
                "MQAR invalid facts")
        require(y[:prefix]==[-100]*prefix and sorted(k for k in seq[prefix:] if k)==sorted(facts)
                and all(y[pos]==facts.get(seq[pos],-100) for pos in range(prefix,16)) and len(r["delay"])==2
                and p["mqar"][r["donor_trial_id"]]["fact_count"]==n,"MQAR query labels or donor")
    for r in p["language"]:
        require(r["text"] in TEXT[r["replicate"]] and len(r["tokens"])==8 and r["split"]==4
                and all(type(t) is int and 0<=t<248320 for t in r["tokens"]),"Language grammar")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("surgery","probe-manifest","model","tokenizer","zoology-source"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--evidence",type=Path,default=HERE.parent)
    parser.add_argument("--out",type=Path,default=HERE/"panels.json")
    args=parser.parse_args()
    require(not args.out.exists(),"Choose a new output path")
    exclude=exclusions(args.evidence,args.surgery,args.probe_manifest)
    keyed,refs,control=memory_panels(exclude["excluded_odd_triples"])
    p=dict(keyed=keyed,references=refs,positive=control,mqar=make_mqar(official_function(args.zoology_source)),
           language=make_language(args.tokenizer,args.model),
           metadata=dict(design="v1.2",seeds=SEEDS,positive_exclusions=exclude,
                         historical_domains=previous_domains(args.evidence),
                         mqar=dict(upstream_commit=UPSTREAM,source_sha256=SOURCE_SHA,base_rows_verified=16,
                                   sequence_length=16,vocabulary_size=64,power_a=.01,num_passes=1,random_non_queries=False,
                                   per_group_seed="replicate seed + 100 * fact_count",extra_delay_tokens=2),
                         language=dict(model_sha256=GGUF,tokenizer_executable_sha256=digest(args.tokenizer),utf8_roundtrips=16,
                                       special_tokens=False,token_count_per_sentence=8,split_after=4)))
    validate(p)
    data=(json.dumps(p,ensure_ascii=False,indent=1)+"\n").encode("utf-8")
    with args.out.open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest())


if __name__=="__main__":
    main()
