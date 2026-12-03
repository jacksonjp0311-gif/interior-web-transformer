"""Supplementary v2.5 error analysis. Read closed seal receipts only, without a model."""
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


PANELS = ("A","B")
SEEDS = (201,202)
ARMS = ("shared","partitioned","v24")
DELAYS = (0,2,8,32)
FACTORS = ("key_pos","value_pos","wording")
GRID = tuple(itertools.product((0,1),repeat=3))
KEYS = tuple(itertools.product(PANELS,SEEDS,ARMS))


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def geometry_check(g,n,d):
    count = g["count"]
    pairs = g["pairs"]
    require(0<=count<=4*(n+d) and pairs==count*(count-1)//2,"Address pair count")
    require(0<=g["exact_collisions"]<=g["collisions"]<=pairs,"Collision counts")
    require(0<=g["max_abs_cosine"]<=1 and
            bool(g["collisions"])==(g["max_abs_cosine"]>=.9),"Collision threshold")
    require(0<=g["rank"]<=min(count,62) and
            bool(g["rank"])==bool(count),"Numerical rank")
    require((1-1e-7 if count else 0)<=g["effective_rank"]<=g["rank"]+1e-4,"Effective rank")


def explain(y,pred,ev,legacy):
    # A pathwise label on the first mismatched token or first length error.
    for j,(ref,got) in enumerate(zip(y,pred)):
        if ref==got:
            continue
        step = ev[j]
        if not legacy:
            if step["alignment"] is None or step["alignment"] < 1.-1e-5:
                return "unaligned"
            if not step["active"]:
                return "inactive"
        return "raw_lost" if step["raw"]!=ref else "blend_lost"
    if len(pred)<len(y):
        return "early_first"
    return "late_first" if len(pred)>len(y) else "exact"


def classify(group,a,q,y):
    other = group["values"][1-(a^q)]
    prefix = next(i for i,(x,z) in enumerate(zip(y,other,strict=True)) if x!=z)
    fact = group["variants"][0]["facts"][str(a)][q]
    words = fact["text"].split()
    require(len(words)==len(fact["ids"]) and [fact["ids"][i] for i in fact["value"]]==y,
            "Nonaligned source words")
    punct = {j for j,i in enumerate(fact["value"]) if all(not c.isalnum() for c in words[i])}
    return prefix,punct


def attributes(y,pred,ev,legacy,prefix,punct):
    kind = explain(y,pred,ev,legacy)
    count = Counter(n=1, prefix_ok=int(pred[:len(y)]==y), early=int(len(pred)<len(y)),
                    late=int(len(pred)>len(y)), target=len(y), emitted=len(pred))
    count[kind]+=1
    count["equal_length"] += len(pred)==len(y)
    count["false_echo"] += any(pred[j]==pred[j-1] and (j>=len(y) or y[j]!=y[j-1]) for j in range(1,len(pred)))
    count["stop_end"] += len(pred)==len(y) and ev[-1]["active"] and (ev[-1]["stop"] or 0)>0
    count["cap_end"] += len(pred)==len(y)==4 and not count["stop_end"]
    count["repeated"] += len(set(y))<len(y)
    count["repeat_exact"] += len(set(y))<len(y) and pred==y
    if prefix:
        count["shared"] += 1
        count["shared_exact"] += pred==y
        count["fork"] += len(pred)>prefix and pred[prefix]==y[prefix]
    if punct:
        count["punct"] += 1
        count["punct_exact"] += pred==y
    tokens = []
    for j,t in enumerate(y):
        reached = j<len(pred)
        z = Counter(expected=1, reached=int(reached))
        native = reached and pred[j]==t
        raw = reached and ev[j]["raw"]==t
        z.update(native=int(native),raw=int(raw),rescue=int(native and not raw),harm=int(raw and not native))
        if reached:
            step = ev[j]
            z["active"] += bool(step["active"])
            if not legacy and step["alignment"] is not None:
                align = step["alignment"]
                require(math.isfinite(align) and abs(align)<=1+1e-5,"Impossible address cosine")
                z["linked"] += 1
                z["aligned"] += align>=1-1e-5
        if j and t==y[j-1]:
            count["legit"] += 1
            count["legit_hit"] += native and pred[j-1]==t
        if j in punct:
            count["punct_tokens"] += 1
            count["punct_hit"] += native
        tokens.append(z)
    return count,tokens


def collect(archive,panels):
    resource = read(archive/"resource.json")
    require(resource["status"]=="complete" and resource["exit_code"]==0,"Seal must be closed successfully")
    summary = read(archive/"summary.json")
    require(summary["selected"] in ARMS[:2] and len(summary["passes"])==len(KEYS),"Incomplete qualification")
    manifest = read(panels/"sha256.json")
    books = {}
    for s in PANELS:
        p = panels/(s+".json")
        require(sha(p)==manifest[p.name],"Book checksum mismatch")
        book = read(p)
        require(book["split"]==s and len(book["groups"])==12,"Panel coverage")
        books[s]=book["groups"]
    # [panel, seed, family, twin, key, value, wording, facts, delay, assignment, query].
    entries = np.full((2,2,3,12,2,2,2,2,4,2,2),-1,dtype=np.int8)
    geom = {}
    general = defaultdict(Counter)
    by_ord = defaultdict(Counter)
    lengths = np.zeros((2,12),dtype=int)
    nrows=0
    path=archive/"predictions.jsonl.gz"
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            s,seed,arm,i,v,n,d,a,q=(row[k] for k in ("split","seed","arm","group","variant",
                                                        "facts","delay","a","q"))
            require(0<=i<12 and 0<=v<8 and n in (1,2) and 0<=q<n and a in (0,1),"Invalid coordinates")
            g=books[s][i]
            variant=g["variants"][v]
            combo=tuple(variant[k] for k in FACTORS)
            require(g["group"]==i and combo in GRID,"Wrong panel factors")
            panel = PANELS.index(s)
            index = (panel,SEEDS.index(seed),ARMS.index(arm),i,*combo,n-1,DELAYS.index(d),a,q)
            require(entries[index]==-1,"Duplicate lane")
            y,pred,events = row["target"],row["generated"],row["steps"]
            require(y==g["values"][a^q] and len(y)==g["length"] and 1<=len(y)<=4 and
                    1<=len(pred)<=4 and pred==[e["winner"] for e in events],"Generation mismatch")
            lengths[panel,i]=len(y)
            entries[index]=int(y==pred)
            legacy=arm=="v24"
            bank=index[:-1]
            if not legacy:
                geo=row["geometry"]
                geometry_check(geo,n,d)
                require(geom.setdefault(bank,geo)==geo,"One bank has conflicting geometry")
            else:
                require(row["geometry"] is None,"Unexpected v2.4 geometry")
            prefix,punct=classify(g,a,q,y)
            counts,tokens=attributes(y,pred,events,legacy,prefix,punct)
            general[arm,n,d].update(counts)
            for j,token in enumerate(tokens,1):
                by_ord[arm,j].update(token)
            nrows += 1
    require(nrows==27648 and (entries!=-1).sum()==nrows and
            all(Counter(x)=={j:3 for j in range(1,5)} for x in lengths),"Incomplete factorial design")
    geometry=defaultdict(list)
    for (p,k,m,i,key,val,w,n,d,a),x in geom.items():
        geometry[PANELS[p],SEEDS[k],ARMS[m],n+1,DELAYS[d]].append(x)
    require(len(geometry)==64 and all(len(x)==192 for x in geometry.values()),"Missing geometry rows")
    # Identical weight for the two seed fits and reciprocal assignments per twin.
    cells = np.stack([entries[...,f,:,:,:f+1].mean(axis=(1,-1,-2)) for f in range(2)],axis=-2)
    require(cells.shape==(2,3,12,2,2,2,2,4) and (cells>=0).all(),"Incomplete paired queries")
    return general,by_ord,geometry,cells,lengths,sha(path)


@lru_cache(None)
def weights(n):
    draws = np.random.default_rng(210901).integers(0,n,size=(10000,2,n))
    return np.stack([(draws==i).sum(2) for i in range(n)],axis=-1)/(2*n)


def paired(left,right):
    require(left.shape==right.shape and left.ndim==2 and left.shape[0]==2,"Need two paired panels")
    diff=left-right
    boot=np.einsum("ijk,jk->i",weights(left.shape[1]),diff,optimize=False)
    lo,hi=np.quantile(boot,[.025,.975])
    return f"{100*diff.mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def table(lines,header,rows):
    lines.extend(["","| "+" | ".join(header)+" |","|"+"|".join(["---"]+["---:"]*(len(header)-1))+"|"])
    for row in rows:
        require(len(row)==len(header),"Incorrect column count")
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def ratio(c,first,denom):
    return f"{c[first]:,}/{c[denom]:,}"


def report(archive,panels):
    general,by_ord,geo,cells,lengths,digest=collect(archive,panels)
    sums={m:sum((x for (a,n,d),x in general.items() if a==m),Counter()) for m in ARMS}
    out=["# Where ordered recall failed","",
        "Delay counts attempted STOREs. Both panel B selectors discarded one competitor, so 32 presented chunks produced 31 committed competitors there. These supplementary descriptions use the [closed predictions](results/seal/predictions.jsonl.gz) "
        f"with SHA-256 `{digest}`. They do not change the primary gates. Each family has 9,216 records, "
        "drawn from 24 twin contexts across two panels. Both seeds, variants, queries, reciprocal assignments "
        "and delays repeat those contexts. Raw and native winners are recorded head outputs. "
        "The diagnostic can check receipt consistency, not regenerate vectors or logits.","",
        "## First sequence error","",
        "Each question contributes once. For the first wrong token, assign missing or mismatched write/read "
        "address first, then inactive confidence, then a wrong raw winner or a raw win displaced after blending. "
        "A missing alignment includes an absent write ordinal. Early and late here require that the entire "
        "overlapping prefix is correct. These labels describe the executed path. They do not identify a "
        "unique cause of failure. The inherited reader lacks ordinal-address and stop instrumentation."]
    fields=("exact","early_first","late_first","unaligned","inactive","raw_lost","blend_lost")
    for c in sums.values():
        require(sum(c[k] for k in fields)==c["n"]==9216,"Nonexclusive error partition")
    table(out,["Arm","N","Exact","Short first","Long first","Address","Inactive","Raw miss","Blend loss"],
          [[m,c["n"],*[("—" if m=="v24" and k in ("unaligned","inactive") else c[k]) for k in fields]]
           for m,c in sums.items()])
    out+=["## Actual native and raw winners by target ordinal","",
          "Expected includes missing generations. A missing ordinal counts as a miss for both winners. Reached "
          "counts the target positions actually emitted. Alignment compares unit addresses for the referenced "
          "fact at that ordinal, with cosine at least 0.99999. Its denominator covers only recorded pairs. "
          "Active counts accepted memory reads among reached positions. Rescue and loss count native-only and "
          "raw-only wins at the same step. Raw winners do not define a separate generated trajectory."]
    table(out,["Arm","Ordinal","Reached / expected","Active / reached","Aligned / paired","Raw / expected",
               "Native / expected","Rescue","Loss"],
        [[m,j,ratio(c,"reached","expected"),ratio(c,"active","reached") if m!="v24" else "—",
          ratio(c,"aligned","linked") if m!="v24" else "—",ratio(c,"raw","expected"),
          ratio(c,"native","expected"),c["rescue"],c["harm"]]
         for (m,j),c in sorted(by_ord.items())])
    out+=["## End signals and excess output","",
          "Short and long include all length errors irrespective of token accuracy. Stop counts positive active "
          "end signals exactly at the target length. Cap counts correct lengths that relied on the four-token "
          "ceiling without an active stop. Prefix counts all expected tokens correct with extra output ignored. "
          "v2.4 always emits four tokens in this comparison. Its exact score for short answers is therefore "
          "constrained by the lack of a stopping interface. The prefix check does not affect qualification."]
    table(out,["Arm","Facts","Delay","N","Exact","Prefix","Short","Long","Stop","Cap"],
        [[m,n,d,c["n"],c["exact"],c["prefix_ok"],c["early"],c["late"],c["stop_end"] if m!="v24" else "—",
          c["cap_end"]] for (m,n,d),c in sorted(general.items())])
    out+=["## Repeats, shared starts and punctuation","",
          "Categories overlap. Repeated targets contain any repeated token. Required adjacent pairs count "
          "positions at which two consecutive identical target tokens were both emitted correctly. Unwanted "
          "echo counts sequences containing an adjacent duplicate outside any required repeat position, "
          "including excess output. Shared starts require two reciprocal values with the same initial token. "
          "Fork scores the first position where the two targets differ, whether or not the prefix was correct. "
          "A punctuation token has a source word containing no alphanumeric character."]
    table(out,["Arm","Exact repeated","Required adjacent pairs","Unwanted echo","Exact shared",
               "Correct fork","Exact punctuated","Punctuation tokens"],
        [[m,*[ratio(c,k,b) for k,b in (("repeat_exact","repeated"),("legit_hit","legit"),("false_echo","n"),
                 ("shared_exact","shared"),("fork","shared"),("punct_exact","punct"),("punct_hit","punct_tokens"))]]
          for m,c in sums.items()])
    out+=["## Paired exact-sequence contrasts","",
          "All contrasts below are percentage point differences with descriptive pointwise 95% percentile "
          "intervals. Within each twin, average both seeds, both assignments and the applicable queries before "
          "resampling 10,000 times with seed 210901, stratified into two equally weighted panels. Resample the "
          "same twins on both sides. No multiplicity correction. Identical observations can give a collapsed "
          "interval even when generalization is uncertain.","",
          "### Factorial interventions","",
          "Each estimate compares factor 1 against factor 0 while averaging over the other two factors and "
          "four delays. Each side includes 12 twins per panel. Counts are pooled over panels and seeds. "
          "Key position reverses key and "
          "relation field order at STORE and READ together. Value position moves the suffix around the span. "
          "Wording changes the lexical cues."]
    rows=[]
    for j,m in enumerate(ARMS):
        for f in range(2):
            z=cells[:,j,:,:,:,:,f,:]
            deltas=[]
            for axis in range(2,5):
                a,b=(z.take(k,axis=axis).mean(axis=(2,3,4)) for k in (1,0))
                deltas.append(paired(a,b))
            rows.append([m,f+1,1536*(f+1),*deltas])
    table(out,["Arm","Facts","Per side","Key position","Value position","Wording"],rows)
    out+=["### Delays relative to immediate","",
          "Average all eight variants within each twin. Positive estimates indicate higher exact accuracy "
          "after competing writes. Each contrast uses 12 twin groups per panel."]
    rows=[]
    for j,m in enumerate(ARMS):
        for f in range(2):
            z=cells[:,j,:,:,:,:,f,:].mean(axis=(2,3,4))
            rows.append([m,f+1,768*(f+1),*[paired(z[:,:,d],z[:,:,0]) for d in (1,2,3)]])
    table(out,["Arm","Facts","Per side","2 − 0","8 − 0","32 − 0"],rows)
    out+=["### Within-length comparisons","",
          "Lengths use different identities. The differences here compare arms on the same identities "
          "within each length. There is no paired causal contrast between lengths. Each row uses only "
          "three twins per panel, retaining all variants and delays. Intervals are correspondingly coarse."]
    rows=[]
    for f in range(2):
        z=cells[:,:,:,:,:,:,f,:].mean(axis=(3,4,5,6))
        for size in range(1,5):
            a,b,h=(z[:,j,:][lengths==size].reshape(2,3) for j in range(3))
            rows.append([f+1,size,768*(f+1),*[f"{100*x.mean():.2f}%" for x in (a,b,h)],
                         paired(a,h),paired(b,h),paired(a,b)])
    table(out,["Facts","Length","Per arm","Shared","Partitioned","v2.4","Shared − v2.4",
               "Partitioned − v2.4","Shared − partitioned"],rows)
    out+=["## Address geometry by panel, fit and arm","",
          "Each row summarizes 192 assignment banks (12 twins × 8 variants × 2 assignments). Each bank is "
          "counted once across the two queries. The address count, numerical rank and participation ratio "
          "are unweighted bank means. Pairs count unordered pairs within each bank, then sum across banks. "
          "Collisions include absolute cosines of at least 0.9. Near-identical counts require signed cosine "
          "at least 0.999999. Maximum is the largest recorded absolute cosine in the row. Repeated writes "
          "are included. Ranks and inner products are numerical receipts. See [the equations](MATH.md)."]
    rows=[]
    for (s,k,m,n,d),banks in sorted(geo.items()):
        def avg(key):
            return f"{sum(x[key] for x in banks)/len(banks):.2f}"
        rows.append([s,k,m,n,d,avg("count"),avg("rank"),avg("effective_rank"),
                     *[sum(x[key] for x in banks) for key in ("pairs","collisions","exact_collisions")],
                     f'{max(x["max_abs_cosine"] for x in banks):.6f}'])
    table(out,["Panel","Seed","Arm","Facts","Delay","Writes","Rank","Effective","Pairs","Collisions",
               "Near-identical","Maximum"],rows)
    return "\n".join(out).rstrip()+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","panels","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    opts=parser.parse_args()
    markdown=report(opts.archive,opts.panels)
    with opts.out.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(markdown)
