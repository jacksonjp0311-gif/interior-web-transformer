"""Recount the primary decision from frozen books, actual emissions and language receipts.

Uses only Python and NumPy. No scoring, model, selector or project modules are imported.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


SPLITS = ("A","B")
SEEDS = (201,202)
ARMS = ("shared","partitioned","v24")
DELAYS = (0,2,8,32)
CELLS = tuple(itertools.product((1,2), DELAYS, range(8)))
VOCAB = 248320
CONTEXTS = 12


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt",encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def token(x):
    return type(x) is int and 0 <= x < VOCAB


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def name(*parts):
    return "/".join(map(str,parts))


@lru_cache(None)
def indexes(n):
    return np.random.default_rng(210901).integers(0,n,size=(10000,n))


def estimates(columns):
    """Each input column is a vector of whole-twin averages or paired differences."""
    keys = list(columns)
    a = np.stack([columns[k] for k in keys],axis=1).astype(float)
    require(a.ndim==2 and len(a)>0 and np.isfinite(a).all(),"Invalid resampling matrix")
    # Sum multiplicities times each value without duplicating whole panels or seeds.
    draws = indexes(len(a))
    mult = np.column_stack([(draws==i).sum(1) for i in range(len(a))])
    boot = np.einsum("ij,jk->ik",mult,a,optimize=False)/len(a)
    bounds = np.quantile(boot,[.025,.975],axis=0)
    return {k:dict(mean=float(a[:,j].mean()),ci95=bounds[:,j].tolist()) for j,k in enumerate(keys)}


def books(panels):
    manifest = json.loads((panels/"sha256.json").read_bytes())
    out = {}
    for split in SPLITS:
        path = panels/(split+".json")
        require(sha(path)==manifest[path.name],"Panel checksum mismatch")
        book = json.loads(path.read_bytes())
        groups = book["groups"]
        require(book["split"]==split and len(groups)==CONTEXTS and len(book["language"])==32,
                "Wrong panel shape")
        require(Counter(g["length"] for g in groups)=={x:3 for x in range(1,5)},"Unbalanced lengths")
        for i,g in enumerate(groups):
            require(g["group"]==i and len(g["values"])==2 and g["values"][0]!=g["values"][1] and
                    all(len(y)==g["length"] and all(map(token,y)) for y in g["values"]),"Invalid twin")
            factors = ["key_pos","value_pos","wording"]
            require(len(g["variants"])==8 and
                    {tuple(v[f] for f in factors) for v in g["variants"]}==set(itertools.product((0,1),repeat=3)),
                    "Incomplete factorial grid")
            roles = {}
            for v in g["variants"]:
                for q,question in enumerate(v["questions"]):
                    key = tuple(question["ids"][question[k]] for k in ("key","relation"))
                    require(roles.setdefault(q,key)==key,"Changed twin identity between variants")
                    for a in (0,1):
                        fact = v["facts"][str(a)][q]
                        require([fact["ids"][j] for j in fact["value"]]==g["values"][a^q] and
                                tuple(fact["ids"][fact[k]] for k in ("key","relation"))==key,
                                "Source fact disagrees with question or assignment")
        out[split] = groups
    return out


def validate_steps(row):
    generated, steps, zero = row["generated"], row["steps"], row["zero"]
    require(len(steps)==len(generated) and 1<=len(steps)<=4 and len(zero)==4 and
            all(map(token,generated+zero)),"Invalid native sequence")
    raw = []
    for j,step in enumerate(steps):
        win,runner,lead = step["winner"],step["runner"],step["lead"]
        require(token(win) and token(runner) and runner!=win and win==generated[j] and
                number(lead) and (lead>0 or (lead==0 and win<runner)) and token(step["raw"]),
                "Invalid native argmax or runner")
        stop, conf = step["stop"], step["confidence"]
        if row["arm"]=="v24":
            require(stop is None and conf is None and step["active"] is True,"Invalid legacy control")
            end = False
        else:
            require(number(stop) and number(conf) and step["active"] is (conf>0),
                    "Invalid presence decision")
            end = conf>0 and stop>0
        require((j==len(steps)-1) == (end or j==3),"Incorrect stop or cursor")
        raw.append(step["raw"])
    return generated,zero,raw


def collect(path, panels):
    cells = defaultdict(dict)
    empty = {}
    for row in lines(path):
        s,seed,arm = row["split"],row["seed"],row["arm"]
        i,v,n,d,a,q = (row[k] for k in ("group","variant","facts","delay","a","q"))
        require(s in SPLITS and seed in SEEDS and arm in ARMS and
                all(type(x) is int for x in (i,v,n,d,a,q)) and
                (n,d,v) in CELLS and 0<=i<CONTEXTS and a in (0,1) and 0<=q<n,"Unexpected lane")
        g = panels[s][i]
        y = g["values"][a^q]
        require(y==row["target"],"Mislabeled query")
        generated,zero,raw = validate_steps(row)
        prompt = tuple(g["variants"][v]["questions"][q]["ids"])
        require(empty.setdefault(prompt,zero)==zero,"Inconsistent empty reset for identical query")
        c = cells[s,seed,arm,n,d,v]
        require((i,a,q) not in c,"Duplicate query")
        c[i,a,q] = (y,generated,zero,raw)
    return cells


def language(path):
    prompts = defaultdict(dict)
    for row in lines(path):
        s,seed,arm,i = (row[k] for k in ("split","seed","arm","index"))
        require(s in SPLITS and seed in SEEDS and arm in ARMS and type(i) is int and
                0<=i<32 and i not in prompts[s,seed,arm],"Invalid or duplicate language row")
        pair = row["zero"],row["carried"]
        base,fresh,full = row["base"],row["fresh"],row["full"]
        require(all(map(number,(*pair,base,fresh,full))) and min(base,fresh,full)>=0,
                "Nonfinite language effect or negative NLL")
        require(pair==(fresh-base,full-base) and fresh==base,"Language delta or zero parity mismatch")
        prompts[s,seed,arm][i] = pair
    return prompts


def observations(c, n, counts):
    require(len(c)==CONTEXTS*2*n,"Incomplete reciprocal panel")
    exact = np.empty((CONTEXTS,2,n))
    other = np.empty_like(exact)
    empty = np.empty_like(exact)
    for (i,a,q),(y,pred,zero,raw) in c.items():
        donor_target,donor,_,_ = c[i,1-a,q]
        require(y!=donor_target and len(y)==len(donor_target),"Invalid donor assignment")
        exact[i,a,q],other[i,a,q],empty[i,a,q] = pred==y,donor==y,zero==y
        counts.update(n=1,hits=int(pred==y),swapped_hits=int(donor==y),zero_hits=int(zero==y),
                      native_tokens=sum(t==p for t,p in zip(y,pred)),
                      raw_tokens=sum(t==p for t,p in zip(y,raw)),target_tokens=len(y),
                      premature=int(len(pred)<len(y)),overrun=int(len(pred)>len(y)),
                      prefix_hits=int(pred[:len(y)]==y),zero_prefix_hits=int(zero[:len(y)]==y),
                      swapped_prefix_hits=int(donor[:len(y)]==y),
                      unwanted_repeat=int(any(pred[j]==pred[j-1] and (j>=len(y) or y[j]!=y[j-1])
                                              for j in range(1,len(pred)))))
    correct = exact.mean(axis=(1,2))
    swapped = other.mean(axis=(1,2))
    zero = empty.mean(axis=(1,2))
    out = dict(exact=correct,swapped=swapped,zero=zero,gain_swapped=correct-swapped,gain_zero=correct-zero)
    if n==2:
        both = exact.prod(axis=2)
        out["joint"] = both.mean(axis=1)
        counts.update(joint_hits=int(both.sum()),joint_n=both.size)
    return out


def evaluate(groups, cells, lang):
    counts = Counter()
    cell_vectors = {}
    for n,d,v in CELLS:
        data = observations(cells[n,d,v],n,counts)
        if d:
            data["retention"] = data["exact"]-.8*cell_vectors[n,0,v]["exact"]
        cell_vectors[n,d,v] = data
    metrics = {}
    for key,data in cell_vectors.items():
        n,d,v = key
        result = estimates(data)
        result.setdefault("retention",None)
        result.setdefault("joint",None)
        tests = dict(accuracy_pass=result["exact"]["mean"]>=(.65 if d else .8),
                     bank_pass=all(result["gain_"+x]["ci95"][0]>0 for x in ("swapped","zero")),
                     joint_pass=n==1 or result["joint"]["mean"]>=.8,
                     retention_pass=not d or result["retention"]["ci95"][0]>=-1e-12)
        metrics[name(n,d,v)] = {**result,**tests,"pass":all(tests.values())}
    per_length = {}
    for n,d in itertools.product((1,2),DELAYS):
        hits = np.mean([cell_vectors[n,d,v]["exact"] for v in range(8)],axis=0)
        for length in range(1,5):
            x = [hits[i] for i,g in enumerate(groups) if g["length"]==length]
            per_length[name(n,d,length)] = x
    lengths = estimates(per_length)
    for key,result in lengths.items():
        result["pass"] = result["mean"] >= (.8 if key.split("/")[1]=="0" else .65)
    require(len(lang)==32,"Incomplete language coverage")
    comparison = estimates({k:[lang[j][i] for j in range(32)] for i,k in enumerate(("zero","carried"))})
    comparison["pass"] = all(comparison[k]["ci95"][1]<=.25 for k in ("zero","carried"))
    passed = comparison["pass"] and all(x["pass"] for x in metrics.values()) and all(
        x["pass"] for x in lengths.values())
    return dict(cells=metrics,lengths=lengths,language=comparison,counts=dict(counts),**{"pass":passed})


def check_receipts(result, archived):
    """Compare every reported gate, point estimate and percentile endpoint."""
    def compare(a,b):
        for key in ("mean","ci95"):
            x=np.asarray(a[key],dtype=float)
            y=np.asarray(b[key],dtype=float)
            require(x.shape==y.shape and np.allclose(x,y,rtol=0,atol=1e-12),
                    "Paired estimate or interval mismatch")
    require(set(result["cells"])==set(archived["cells"]) and
            set(result["lengths"])==set(archived["lengths"]) and
            set(archived["language"])=={"zero","carried"},"Incomplete result grid")
    for cell,x in result["cells"].items():
        y = archived["cells"][cell]
        require(x["pass"] is y["pass"],"Cell decision mismatch")
        compare(x["exact"],y["exact"])
        compare(x["gain_swapped"],y["swap_gain"])
        compare(x["gain_zero"],y["zero_gain"])
        # The scorer stores the one-key assignment score under joint too.
        compare(x["joint"] or x["exact"],y["joint"])
        if x["retention"] is not None:
            compare(x["retention"],y["retention"])
    for size,x in result["lengths"].items():
        compare(x,archived["lengths"][size])
    for bank in ("zero","carried"):
        compare(result["language"][bank],archived["language"][bank])


def audit(archive,panels):
    panel = books(panels)
    summary = json.loads((archive/"summary.json").read_bytes())
    selected = summary["selected"]
    require(selected in ARMS[:2],"Unexpected selection")
    predictions = archive/"predictions.jsonl.gz"
    lang_path = archive/"language.jsonl"
    records = collect(predictions,panel)
    ordinary = language(lang_path)
    arms = {}
    for k in itertools.product(SPLITS,SEEDS,ARMS):
        table = {c:records[k+c] for c in CELLS}
        arms[name(*k)] = evaluate(panel[k[0]],table,ordinary[k])
        check_receipts(arms[name(*k)],summary["details"][name(*k)])
    passes = {k:x["pass"] for k,x in arms.items()}
    primary = all(passes[name(s,seed,selected)] for s in SPLITS for seed in SEEDS)
    require(passes==summary["passes"] and summary["primary"] is primary,"Primary decision mismatch")
    return dict(selected=selected,primary=primary,passes=passes,arms=arms,
                native_rows=sum(len(c) for c in records.values()),language_rows=sum(len(x) for x in ordinary.values()),
                predictions_sha256=sha(predictions),language_sha256=sha(lang_path),
                scope="The bootstrap resamples whole twin groups, or whole language prompts, within each fit and panel. "
                      "Token counts compare actual free-running steps with expected positions, counting missing positions "
                      "as misses. Prefix hits ignore excess output only in a supplementary diagnostic. "
                      "Native scores, raw winners, confidence, stop values, and NLL changes are measured receipts. "
                      "This audit evaluates the primary gates only. Structural eligibility and extensions are separate.")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("archive","panels","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    args = ap.parse_args()
    summary = audit(args.archive,args.panels)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:x for k,x in summary.items() if k!="arms"}))
