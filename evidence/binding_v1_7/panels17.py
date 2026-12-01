"""Preregistered synthetic English binding panels. Offline llama.cpp tokenization only."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
MODEL_SHA256 = "671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7"
SEEDS = {"train": 170711, "dev": 170712, "A": 170713, "B": 170714}
FILENAMES = {"train":"train.json","dev":"dev.json","A":"qualification_A.json","B":"qualification_B.json"}
DELAYS = (2, 8, 32)
VARIANTS = ("A","C","change1","change2","reverse","single","single_donor")
SEPARATOR = "<|endoftext|>"
SEP_ID = 248044

# Plain English nouns, independent of scores and free of model-selected examples.
WORD_POOL = """
apple bread stone shell horse table ribbon cable planet wheel silver chair
forest copper brush anchor drum lemon pepper bridge owl coat cloud marble
garden beach river shirt spoon button pillow olive coral tiger bell book
tower paper chalk honey clock boot leaf melon mouse pearl sleeve blanket
door peach bottle needle glass grape fire trunk violin comet plate kettle
train island barn flower drum orange card carrot velvet shark crow pepper
ladder rabbit sweater cap window eagle scarf desk lamp berry crown roof
baker cat wing gold rose rice canoe finger plum yarn branch dog cave
bean balloon bear sail water wheel saddle flute hat hammer piano paint
basket acorn goose corn lily nest monarch reed orange globe horn curry
turtle mirror brick frog spoon chest parrot glove wagon dune fin lemon
pebble palace oak square field lock coin cream cherry rope mint carpet
vase mug notebook whale cotton star cove pond hill fern ash wolf lake
leaf spoon beacon skull camel sponge lace ink shoe chimney loop scale
towel dove bicycle creek mask lunch wheat ice mat lizard hook prince
bat batten orchid hammer iris lagoon crystal shell brain arrow vase
sugar carpet cactus crab jacket walnut pouch bark lime pebble shovel
window strap squash brush rabbit copper sketch whistle seed feather pine
bench carpet teapot scarf mango lake violin sail spear dust sword maze
peanut canyon melon soap potato bicycle cherry rope berry pepper ring
syrup carpet pencil yarn mint beak fish hair cup stone goose desk boat
pond lace snow baby box bell castle peach elder fence chess acorn wheel
""".split()
NAMES = """
Emma Paul Mary James Alice David Peter Jane Sarah John Kate Jack
Anna Ben Lucy Henry Grace Mark Rose Simon Ruby Luke Emily
George Adam Julia Thomas Lily Daniel Nina Tim Lisa Sam Laura
Eric Mark Nancy Amy Alan Beth Frank Max Holly Steve Linda
Tom Clara Iris Oliver Alice Peter Emma Helen Glen James Maria
Diana Scott Tony Joe Nora Clara Kevin Joan Fred Leon Oscar
Walter Bruce Jean Susan Janet Chris Felix Roy Eva Blake Gary
Adam Sean Sara Emma Victor Carl Karen Owen Rachel John Jim
""".split()

# Each split uses two syntactically distinct statement/completion templates.
# The whole sentence, including the leading space and terminal period, is stored.
FAMILIES = {
    "train": [
        ("{name} marked the box with", "dawn", "birds"),
        ("On the gate, {name} wrote", "dusk", "frogs"),
        ("{name} marked the door with", "noon", "boats"),
        ("On the case, {name} wrote", "midnight", "owls")],
    "dev": [
        ("In the ledger, {name} chose", "breakfast", "carts"),
        ("The log lists {name} under", "evening", "clouds"),
        ("In the journal, {name} chose", "sunrise", "trains"),
        ("The list puts {name} under", "sunset", "lamps")],
    "A": [
        ("The ticket for {name} reads", "recess", "bells"),
        ("The slip issued to {name} says", "lunch", "drums"),
        ("The form for {name} reads", "tea", "flags"),
        ("The card sent to {name} says", "dinner", "kites")],
    "B": [
        ("A message from {name} says", "spring", "ducks"),
        ("According to the letter, {name} picked", "summer", "bees"),
        ("A memo from {name} says", "autumn", "crows"),
        ("According to the note, {name} picked", "winter", "geese")],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value,ensure_ascii=False,indent=1,allow_nan=False)+"\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Tokenizer:
    """Use the pinned GGUF tokenizer through a vocabulary-only executable, without loading a model for inference."""
    def __init__(self, executable, model):
        self.executable = str(executable)
        self.model = str(model)
        self.cache = {}

    def fill(self, texts):
        todo=sorted(set(texts)-self.cache.keys())
        if not todo:
            return
        require(all(t and SEPARATOR not in t for t in todo),"Unexpected empty or reserved text")
        for begin in range(0,len(todo),2048):
            group=todo[begin:begin+2048]
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/"binding-prompts.txt"
                path.write_bytes(SEPARATOR.join(group).encode("utf-8"))
                run=subprocess.run([self.executable,"--model",self.model,"--file",str(path),"--ids","--no-bos","--no-escape"],
                                   stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
                require(run.returncode==0,"Local llama-tokenize failed")
                ids=json.loads(run.stdout)
            pieces=[[]]
            for token in ids:
                if token==SEP_ID: pieces.append([])
                else: pieces[-1].append(token)
            require(len(pieces)==len(group) and all(pieces),"Unexpected tokenizer split or special-token settings")
            self.cache.update(zip(group,pieces,strict=True))

    def __getitem__(self,text):
        return self.cache[text]


def historical_ids():
    """Exclude prior synthetic inputs and named candidate IDs. Common prose words may have occurred as ordinary text."""
    earlier=HERE.parent/"native_v1_6"
    spec=importlib.util.spec_from_file_location("binding17_historical_panels",earlier/"panels.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    known=mod.historical()
    dev=json.loads((earlier/"development.json").read_bytes())
    sealed=json.loads((earlier/"holdout.json").read_bytes())
    for rows in (dev["train"],dev["dev"],dev["retention_dev"],*sealed["replications"].values()):
        for r in rows:
            for group in ("histories","queries","candidates","unrelated"):
                for ids in r.get(group,[]):
                    if isinstance(ids,int): known.add(ids)
                    else: known.update(ids)
            for group in ("history","query","cues"): known.update(r.get(group,[]))
            if "cue" in r: known.add(r["cue"])
            for ids in r.get("competing",{}).values(): known.update(ids)
    return known


def assign_pools(tok):
    words=list(dict.fromkeys(WORD_POOL)); names=list(dict.fromkeys(NAMES))
    tok.fill(" "+x for x in words+names)
    excluded=historical_ids()
    def eligible(items):
        return [x for x in items if len(tok[" "+x])==1 and tok[" "+x][0] not in excluded]
    # Reserve template and neutral vocabulary so the queried answer never occurs literally in the query.
    neutral=set(" ".join(str(field).lower() for families in FAMILIES.values() for row in families for field in row).replace(",","").split())
    words=eligible([w for w in words if w not in neutral]); names=eligible(names)
    rng=random.Random(170700)
    rng.shuffle(words); rng.shuffle(names)
    require(len(words)>=144 and len(names)>=48, f"Insufficient single-token, history-disjoint words/names ({len(words)}/{len(names)})")
    return {s:(words[i*36:i*36+32],words[i*36+32:(i+1)*36],names[i*12:(i+1)*12])
            for i,s in enumerate(SEEDS)}


def form_details(order, name):
    if name=="reverse":
        order=order[::-1]
    if name in ("single","single_donor"):
        order=[0]
    first={"A":0,"C":1,"change1":2,"change2":0,"single":0,"single_donor":1,"reverse":0}[name]
    second={"A":1,"C":0,"change1":1,"change2":3,"single":None,"single_donor":None,"reverse":1}[name]
    return order,[first,second]


def stage_texts(split,pools,tok):
    words,third,names=pools
    rng=random.Random(SEEDS[split])
    order=[0,0,1,1]; rng.shuffle(order)
    # Each true role takes one candidate position in each quartile over the four contexts.
    quarters=[list(range(i,i+8)) for i in (0,8,16,24)]
    for quarter in quarters: rng.shuffle(quarter)
    rotation=rng.sample(range(4),4)
    contexts=[]
    for i,(prefix,time,subject) in enumerate(FAMILIES[split]):
        keys=names[3*i:3*i+2]
        rival=names[3*i+2]
        roles=[quarters[(rotation[role]+i)%4][i] for role in range(4)]
        selected=[words[j] for j in roles]
        chunks=[" "+prefix.format(name=k) for k in keys]
        default=([0,1] if not order[i] else [1,0])
        forms={}
        for tag in VARIANTS:
            ordering,answers=form_details(default,tag)
            forms[tag]=dict(key_order=ordering,answers=[None if a is None else selected[a] for a in answers],
                            histories=[chunks[j]+" "+selected[answers[j]]+"." for j in ordering])
        comp=" "+prefix.format(name=rival)+" "+third[i]+"."
        short=[f" {subject.capitalize()} moved.",f" {subject.capitalize()} returned.",f" {subject.capitalize()} stopped.",
               f" {subject.capitalize()} gathered."]
        long=[f" {start}{subject} {verb}{ending}." for start in ("The ","Some ","Several ","")
              for verb in ("moved","returned","stopped","gathered") for ending in
              (f" at {time}",f" again at {time}",f" together at {time}",f" a little before {time}",f" by the path at {time}",
               f" over the quiet hill at {time}")]
        tok.fill([comp,*long,*short])
        # Authentic ordinary input at matching duration, with no queried cue in any delay.
        target_ids={tok[" "+w][0] for w in words}
        good=lambda t: not target_ids.intersection(tok[t])
        short=[s for s in short if good(s)]
        long=[s for s in long if good(s) and len(tok[s])==len(tok[comp])]
        require(short and long, f"Empty duration-matched interference family {split}/{i}")
        require(good(comp),"Competing chunk contains a panel candidate")
        schedule=[rng.choice(long if step in DELAYS else short) for step in range(1,33)]
        contexts.append(dict(context_id=i,replicate=split,key_names=keys,value_words=selected,queries=chunks,
                             form=forms,unrelated=schedule,competing={str(j):comp for j in DELAYS},
                             shuffle_context_id=(i+1)%4, family=dict(grammar=prefix,neutral_time=time,neutral_subject=subject),
                             competitor_name=rival,competitor_word=third[i]))
    return contexts


def make_split(split,pools,tok):
    words,_,_=pools
    obj=stage_texts(split,pools,tok)
    primary=[]
    full_parts=[]
    for c in obj:
        primary.extend(c["queries"]+c["unrelated"]+list(c["competing"].values()))
        for q in c["queries"]:
            for w in words: full_parts.append(([q," "+w],q+" "+w))
        for tag,form in c["form"].items():
            primary.extend(form["histories"])
            for q in c["queries"]:
                for delay,kind in [(0,"immediate")]+[(d,t) for d in DELAYS for t in ("unrelated","competing")]:
                    suffix=c["unrelated"][:delay].copy()
                    if kind=="competing": suffix[-1]=c["competing"][str(delay)]
                    parts=form["histories"]+suffix+[q]
                    full_parts.append((parts,"".join(parts)))
    tok.fill(primary)
    tok.fill([full for _,full in full_parts])
    for parts,whole in full_parts:
        require(sum((tok[x] for x in parts),[])==tok[whole],"Concatenated token boundaries do not reproduce intact text")
    contexts=[]
    for c in obj:
        keys=[tok[" "+name][0] for name in c["key_names"]]
        query=[tok[q] for q in c["queries"]]
        ids=[tok[" "+w][0] for w in c["value_words"]]
        require(all(q.count(k)==1 for q,k in zip(query,keys,strict=True)) and len(query[0])==len(query[1]),
                "One key token per query is required")
        forms={}
        for tag,row in c["form"].items():
            hs=[tok[x] for x in row["histories"]]
            answers=[None if x is None else tok[" "+x][0] for x in row["answers"]]
            kp=[]; vp=[]
            for h,j in zip(hs,row["key_order"],strict=True):
                require(h.count(keys[j])==1 and h.count(answers[j])==1 and h[-2]==answers[j],
                        "Key/answer must be single ordinary tokens in their statement")
                kp.append(h.index(keys[j])); vp.append(h.index(answers[j]))
            forms[tag]=dict(key_order=row["key_order"],answers=answers,histories=hs,history_text=row["histories"],
                            key_positions=kp,value_positions=vp)
        contexts.append(dict(context_id=c["context_id"],replicate=split,key_names=c["key_names"],key_ids=keys,
                             values=ids,value_words=c["value_words"],queries=query,query_text=c["queries"],
                             query_key_positions=[q.index(k) for q,k in zip(query,keys,strict=True)],
                             form=forms,unrelated=[tok[x] for x in c["unrelated"]],unrelated_text=c["unrelated"],
                             competing={k:tok[x] for k,x in c["competing"].items()},competing_text=c["competing"],
                             family=c["family"],shuffle_context_id=c["shuffle_context_id"],
                             competitor_name=c["competitor_name"],competitor_word=c["competitor_word"]))
    result=dict(version="1.7.0",split=split,seed=SEEDS[split],candidates=[tok[" "+x][0] for x in words],
                candidate_words=words,contexts=contexts,
                token_checks=dict(full_prompt_and_continuation_pairs=len(full_parts),bos=False,model_sha256=MODEL_SHA256))
    validate(result)
    return result


def validate(book):
    split=book["split"]; candidates=book["candidates"]; contexts=book["contexts"]
    require(split in SEEDS and book["seed"]==SEEDS[split] and len(candidates)==len(set(candidates))==32
            and len(set(book["candidate_words"]))==32 and len(contexts)==4,"Incomplete split")
    roles=[[] for _ in range(4)]; orders=[]; names=set(); values=set()
    for c in contexts:
        a,b,x,y=c["values"]; k=c["key_ids"]
        require(not values.intersection(c["values"]) and not names.intersection(k),"Repeated context identity")
        values.update(c["values"]); names.update(k)
        for j,val in enumerate(c["values"]): roles[j].append(candidates.index(val)//8)
        require(len(set(c["values"]))==4 and len(set(k))==2 and set(k).isdisjoint(candidates),"Invalid cue identities")
        require(all(set(q).isdisjoint(candidates) for q in c["queries"]),"Query leaks a candidate")
        f=c["form"]; require(set(f)==set(VARIANTS),"Missing matched history")
        require(f["A"]["answers"]==[a,b] and f["C"]["answers"]==[b,a] and f["change1"]["answers"]==[x,b]
                and f["change2"]["answers"]==[a,y],"Crossed targets disagree")
        require(f["single"]["answers"]==[a,None] and f["single_donor"]["answers"]==[b,None],"Single target mismatch")
        require(f["reverse"]["histories"]==f["A"]["histories"][::-1],"Order control mismatch")
        require(Counter(sum(f["A"]["histories"],[]))==Counter(sum(f["C"]["histories"],[])),"Unequal crossed multisets")
        order=f["A"]["key_order"]; orders.append(tuple(order))
        for tag,j in (("change1",0),("change2",1)):
            for idx,fact in enumerate(order):
                left=f["A"]["histories"][idx]; right=f[tag]["histories"][idx]
                diff=[i for i,(u,v) in enumerate(zip(left,right,strict=True)) if u!=v]
                require(diff==([f["A"]["value_positions"][idx]] if j==fact else []),"Collateral history change")
        for step in DELAYS:
            require(len(c["unrelated"][step-1])==len(c["competing"][str(step)]),"Unequal interference durations")
        if any(set(candidates + k).intersection(d) for d in c["unrelated"]+list(c["competing"].values())):
            raise ValueError("Interfering chunk contains a registered answer or queried name")
    require(all(sorted(q)==[0,1,2,3] for q in roles) and orders.count((0,1))==orders.count((1,0))==2,
            "Unbalanced candidate position or fact order")


def load(split,directory=HERE):
    require(split in FILENAMES,"Unknown split")
    directory=Path(directory)
    expected=json.loads((directory/"panel_sha256.json").read_bytes())[FILENAMES[split]]
    data=(directory/FILENAMES[split]).read_bytes()
    require(digest(data)==expected,"Panel hash mismatch")
    result=json.loads(data)
    require(result["split"]==split,"Wrong input split")
    validate(result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    with args.model.open("rb") as model: model_hash=hashlib.file_digest(model,"sha256").hexdigest()
    require(model_hash==MODEL_SHA256,"Wrong local GGUF digest")
    tok=Tokenizer(args.tokenizer,args.model)
    pools=assign_pools(tok)
    books={s:make_split(s,pools[s],tok) for s in SEEDS}
    hashes={}
    args.out.mkdir(parents=True,exist_ok=True)
    for s,data in books.items():
        raw=encoded(data); name=FILENAMES[s]
        with (args.out/name).open("xb") as output: output.write(raw)
        hashes[name]=digest(raw)
    with (args.out/"panel_sha256.json").open("xb") as output: output.write(encoded(hashes))
    print(json.dumps(hashes))


if __name__=="__main__":
    main()
