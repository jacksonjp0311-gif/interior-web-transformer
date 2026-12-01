"""Deterministic public generator. Development and final scoring read separate manifest files."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
SEEDS={"train":160601,"dev":160602,"retention_dev":160603,"A":160611,"B":160612}
KEYS=(100,101,102,103)
SIZES={"train":8,"dev":8,"retention_dev":2,"A":6,"B":6}

def encoded(obj):
    return (json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+"\n").encode()

def historical():
    used=set(range(128))
    path=HERE.parent/"first_writer_v1_3"/"prepare.py"
    import importlib.util
    spec=importlib.util.spec_from_file_location("historical_ids",path)
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    prior,_,_=api.historical_inputs(HERE.parent)
    used.update(prior)
    for name in ("first_writer_v1_3","transport_v1_4","read_v1_5"):
        j=json.loads((HERE.parent/name/"panels.json").read_bytes())
        for pool in ("keyed","references","positive"):
            for r in j[pool]:
                for field in ("history","query","delay"): used.update(r.get(field,[]))
    return used

def token_groups():
    used=historical()
    rng=random.Random(160600)
    cues=rng.sample([i for i in range(20000,150000) if i not in used],5*1024)
    neutrals=rng.sample([i for i in range(151000,193000) if i not in used],5*1024)
    return {name:(cues[i*1024:(i+1)*1024],neutrals[i*1024:(i+1)*1024]) for i,name in enumerate(SEEDS)}

def history(key,cue,neutral,form):
    return [key,neutral,cue] if form else [neutral,key,cue]

def generate(name):
    rng=random.Random(SEEDS[name])
    cue_pool,neutral_pool=token_groups()[name]
    rng.shuffle(cue_pool)
    count=SIZES[name]
    single=name in ("train","dev")
    rows=[]
    # Development common-proposal checks intentionally share a small fixed neutral vocabulary.
    short=neutral_pool[:4]
    longer=[neutral_pool[4:7],neutral_pool[7:10]]
    cdev_competitors=[[103,neutral_pool[10],neutral_pool[11]],[103,neutral_pool[12],neutral_pool[13]]]
    for context in range(count):
        keys=rng.sample(KEYS,3) if name!="retention_dev" else [100,101,103]
        ns=neutral_pool[32+64*context:32+64*(context+1)]
        facts=1 if single else 2
        candidate_sets=[]; pair_cues=[]; forms=[]
        for i in range(facts):
            split=64*context+32*i
            options=cue_pool[split:split+32]
            pair_cues.append(options[:2])
            rng.shuffle(options)
            candidate_sets.append(options)
            forms.append(rng.choice([False,True]))
        delays=[]; competitors={}
        if not single:
            for step in range(1,33):
                if step in (2,8,32):
                    delays.append(rng.choice(longer) if name=="retention_dev" else [ns[step+2],ns[36+step%5],ns[42+step%7]])
                    competitors[str(step)]=(rng.choice(cdev_competitors) if name=="retention_dev" else
                                            history(keys[2],ns[51+step%7],ns[43+step%6],rng.choice([True,False])))
                else:
                    delays.append([rng.choice(short) if name=="retention_dev" else ns[step+2]])
        for lane in (0,1):
            tid=2*context+lane
            values=[v[lane] for v in pair_cues]
            histories=[history(keys[i],values[i],ns[i],forms[i]) for i in range(facts)]
            row=dict(trial_id=tid,replicate=name,context_id=context,lane=lane,donor_trial_id=tid^1)
            if single:
                row.update(history=histories[0],cue_id=values[0],query=[keys[0]],candidates=candidate_sets[0])
            else:
                row.update(histories=histories,cues=values,queries=[[keys[i]] for i in range(2)],
                           candidates=candidate_sets,unrelated=delays,competing=competitors)
            rows.append(row)
    return rows

def manifests():
    language=json.loads((HERE.parent/"qualification_v1_2"/"panels.json").read_bytes())["language"]
    return {"development.json":dict(train=generate("train"),dev=generate("dev"),retention_dev=generate("retention_dev"),
                                    language_train=language[:4]),
            "holdout.json":dict(replications={s:generate(s) for s in ("A","B")},language_test=language[8:16])}

def load(path,pin):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin:
        raise ValueError("Manifest SHA-256 differs")
    return json.loads(raw)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fresh-directory",type=Path,required=True)
    dest=ap.parse_args().fresh_directory
    dest.mkdir(exist_ok=False)
    pins={}
    for name,data in manifests().items():
        raw=encoded(data)
        (dest/name).write_bytes(raw)
        pins[name]=hashlib.sha256(raw).hexdigest()
    (dest/"manifest_sha256.json").write_bytes(encoded(pins))
    print(json.dumps(pins))
