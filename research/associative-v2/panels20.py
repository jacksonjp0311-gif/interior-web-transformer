"""Prepare new token panels without a model forward or access to model predictions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "causal-v1-9"))
sys.path.insert(0, str(RESEARCH / "observability-v1-8"))
import panels as older
import panels19

SIZES = {"train": 16, "dev": 8, "A": 16, "B": 16}
SEEDS = (200101, 200201, 200301, 200401)
VERBS = (("packed", "carried"), ("chose", "bought"), ("collected", "received"), ("borrowed", "ordered"))
# Four nonoverlapping sets of short, authored sentences. Last token is the language endpoint.
LANG = (
    ("The garden gate was open", "Her coat had four buttons", "They arrived before sunset", "He poured a cup of tea", "The nurse washed her hands", "A bird flew across the yard", "We heard the morning bells", "The towels dried in the sun"),
    ("A child opened the window", "The lights came on at dusk", "They met beside the fountain", "Fresh leaves covered the path", "The oven was still warm", "We ate our lunch outside", "A quiet road led home", "She took the stairs slowly"),
    ("The kettle began to whistle", "She sent the letter yesterday", "At noon the rain stopped", "The children washed the plates", "They waited beside the river", "The baker locked the door", "A soft wind bent the grass", "We reached the coast at dawn"),
    ("The boat returned to shore", "Two friends shared a meal", "The driver checked the mirror", "The laundry hung outside", "He opened the gate gently", "The moon rose above the hills", "We heard footsteps in the hall", "Morning sunlight filled the room"),
)
EXTRA = """abbey accent agency aircraft airport alarm album almond alley alloy alpine altar amber angel anthem apartment archive arena armor army aroma arsenal artery article artist ash atlas avenue award axle ballet bamboo bandit banner banquet barge barrel barrier basil bass batch beacon beast beauty beetle beret bicycle bison blade bloom blossom blues blush boiler border borough bounce bounty bow braid brake brass breeze brew bronze brook bubble bud budget buffet buffalo buggy builder bumblebee bunker burden bureau burger burr bush butter buyer cabin cactus cadet calf canal canyon capital captain carbon cargo carrier catalog cavern cedar cellar cello cement census ceramic cereal champion chapel chapter charity charter cheek cheer cherry chip choir chorus cinema citizen city clarity clerk climate cloak closet club coach coast cobalt cobra coconut code colony column comedy copper coral cord core county course cousin cowboy craft cream crescent crowd curve dairy dancer dealer debit debut decade deck degree deity delta depot desert design detail device diary diesel diner dining dinner diode diploma diver doctor domain donkey donor dose draft dragon drape dressing drift driver drone dryer dune duty dwarf earth ecology editor educator effect elder election elegance elite emerald empire enamel ending energy estate ethics event exam example excess exhibit export fabric factor factory fairy family famine farmer fauna favor feast fiber fiction figure finale finance flavor fleet flora focus footage foreign format forum foster fraction freight fringe fuel fusion future gala gallery gamble garage gateway gauge gender genius genre gesture giant gift glacier glance glory glyph gossip grade grammar granite graphic gravity grease greenhouse grief groom group growth guardian guide gulf habit habitat harbor haven hazard header health hearth heaven helper heritage hero hiking holder horizon horror hostel household housing humor hunter hurdle husband hybrid idea image impact import income infant injury input insight instance issue ivory jacket janitor journey judge jungle junior jury keeper keynote kingdom label labor lagoon landlord language laser lasting layer leader league leather lecture ledger legacy legend leisure letter level liberty lifeboat light limit liquor literacy lobby logic lottery lover loyalty luxury lyric magic major maker maker manor manuscript marine market marriage mason mass master matter mayor meadow medium member memoir memory mercy merit metal method metric migrant miner ministry miracle mission mixture mobile mode module moment monarch monk monster month moral motion motive muscle myth nation nature navy nectar neighbor nerve neon nephew news niche noise noon north notice novel nurse object observer offer opera opinion option orbit order origin orphan ounce output owner oxygen oyster palace palette parade pardon parent parish park partner passage pasture patron pause payment peace peak pension period permit person phase phrase physics pitch pilot pioneer place planet plaza pleasure plot plow plush poetry pollen portrait postage poster premium presence pressure priest prince printer prison privacy prize process produce profile profit project promise proof proper property prophet prose protein public pulse pump pupil purpose quality quarter quest queue quota quote radar radius ranch ranger rate rating ratio reader reason rebel receipt record recruit reef refuge regard region register reign relief remedy rental repair report rescue reserve resort result retail return review reward rhythm rider right ritual rival role romance rookie routine rubber rumor runner rural sailor saint salary sample scholar science scope script sector sequel serial series server session setup shadow shelter sheriff sibling signal silence singer sister sketch skill slogan society soldier solo solution sonar soul source space speaker species speed spirit sponsor sport spouse spy squad stadium standard station status steam stock studio subject subway suburb summit summer supper supply survey switch symbol symptom system talent tariff taste tavern tax teacher temple tenant tender tenor tension term terrain terror thesis thief thought threat thrift thunder theater tilt timing title token topic tourist tower track trader traffic trait transit treason treaty tribute troop trust trunk tutor union universe update upgrade urban user utility vacuum valley value vector velvet vendor venue verdict version veteran victory viewer village virtue vision visit visitor volume voyage wage waiter walnut warning warmth washer waterway wealth weather weekday welfare western widow widget wildlife wisdom witness wonder worker world worth writer yogurt youth zeal zenith""".split()

def dump(path, value):
    with path.open("xb") as stream:
        stream.write((json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode())

def generate(model, tokenizer, target):
    with model.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != older.MODEL_SHA256:
            raise ValueError("Incorrect local GGUF")
    tok = older.Tokenizer(tokenizer, model)
    banned = older.prior_token_ids()
    for fname in older.FILENAMES.values():
        banned.update(json.loads((older.HERE / "panels" / fname).read_bytes())["candidates"])
    for split in SIZES:
        for row in json.loads((RESEARCH / "causal-v1-9" / "panels" / (split + ".json")).read_bytes())["groups"]:
            banned.update(row["candidates"])
    vocabulary = older.eligible(tok, sorted(set(panels19.WORDS + EXTRA)), banned)
    random.Random(200001).shuffle(vocabulary)
    assert len(vocabulary) >= 160
    # One-token call signs support the same address layout across split-specific grammar.
    names = sorted(set(older.NAMES) | {w.capitalize() for w in vocabulary[160:]})
    tok.fill(names + ["\n" + n for n in names] + ["\n"])
    names = [n for n in names if len(tok[n]) == 1 and tok["\n"+n] == tok["\n"] + tok[n]]
    random.Random(200002).shuffle(names)
    assert len(names) >= 80
    all_books = {}
    for i, (split, n) in enumerate(SIZES.items()):
        rng = random.Random(SEEDS[i])
        pool = vocabulary[i*40:i*40+32]
        distractor_values = vocabulary[i*40+32:i*40+40]
        primary_names = names[20*i:20*i+12]
        other_names = names[20*i+12:20*i+20]
        action, action2 = VERBS[i]
        events = ["heard birds outside", "walked home slowly", "waved from afar", "waited until noon"]
        unrelated = ["\n"+p+" "+event for p in other_names for event in events]
        competing = ["\n"+p+" "+action+" the "+distractor_values[(j+k)%8] for j,p in enumerate(other_names) for k in range(4)]
        tok.fill(unrelated + competing + list(LANG[i]))
        book = {"split":split, "seed":SEEDS[i], "language":[{"ids":tok[t],"text":t} for t in LANG[i]], "groups":[]}
        for g in range(n):
            keys = rng.sample(primary_names, 4)
            tw = pool[2*g:2*g+2]
            words = tw + rng.sample([w for w in pool if w not in tw], 2)
            verb = (action, action2)[g%2]
            forms = {str(a):["\n"+key+" "+verb+" the "+words[(j^a) if j < 2 else j] for j,key in enumerate(keys)] for a in (0,1)}
            asks = ["\n"+key+" "+verb+" which item?\nAnswer: the" for key in keys]
            texts = [t for row in forms.values() for t in row] + asks
            tok.fill(texts + [t + " "+w for t in asks for w in words] + [t+q for t in forms["0"] for q in asks] + [t+u for t,u in zip(forms["0"], forms["0"][1:])])
            candidates = list(pool)
            rng.shuffle(candidates)
            vals = [tok[" "+w][0] for w in words]
            ids = [tok[" "+w][0] for w in candidates]
            order = rng.sample(range(4),4)
            dist = rng.sample(unrelated,32)
            comp = rng.sample(competing,32)
            for j,key in enumerate(keys):
                for a in (0,1):
                    f = tok[forms[str(a)][j]]
                    assert f[1] == tok[key][0] and f[-1] == vals[(j^a) if j<2 else j]
                q = asks[j]
                assert tok[q][1] == tok[key][0] and set(tok[q]).isdisjoint(ids)
                for w in words:
                    assert tok[q+" "+w] == tok[q]+tok[" "+w]
                for t in forms["0"]:
                    assert tok[t+q] == tok[t]+tok[q]
            for t,u in zip(forms["0"], forms["0"][1:]):
                assert tok[t+u] == tok[t]+tok[u]
            assert all(set(tok[t]).isdisjoint(ids) for t in dist+comp)
            assert Counter(sum((tok[t] for t in forms["0"]),[])) == Counter(sum((tok[t] for t in forms["1"]),[]))
            book["groups"].append({"group":g,"family":verb,"keys":keys,"words":words,"values":vals,"candidates":ids,"order":order,
                "facts":{a:[tok[t] for t in row] for a,row in forms.items()},"questions":[tok[t] for t in asks],
                "unrelated":[tok[t] for t in dist],"competing":[tok[t] for t in comp]})
        all_books[split] = book
    candidates = [set(book["groups"][0]["candidates"]) for book in all_books.values()]
    assert len(set.union(*candidates)) == 128
    target.mkdir(parents=True,exist_ok=False)
    for s,book in all_books.items():
        dump(target/(s+".json"),book)
    dump(target/"sha256.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.glob("*.json"))})

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args()
    generate(a.model,a.tokenizer,a.out)
