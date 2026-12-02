"""Prepare disjoint synthetic text and verify the exact local GGUF tokenization."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
SEEDS = {"train": 190111, "dev": 190211, "A": 190311, "B": 190411}
SIZES = {"train": 16, "dev": 12, "A": 24, "B": 24}
# Common nouns are authored inventory. Sampling does not consult any checkpoint output.
WORDS = """alphabet ambulance anchor ankle ant antenna apple arch arrow artist attic axe badge bagel balloon bandage basin basket bat battery beacon bead bean beard bed beet bell belt bench bicycle birch biscuit blanket block blouse board bolt bone bonnet boot bottle bowl box bracelet branch brick broom brush bucket buckle bulb bull bullet bun bundle button cabbage cabinet cabin cable cage cake calculator calendar camera camp candle cane canoe canvas cap cape carpet carrot carton cart cash cassette castle cat chain chalk chair cheese cherry chest chicken chimney chip chocolate circle clam clamp clay cliff clip clock closet cloth cloud clover coat cocoa coffee coil coin collar comb comet compass cork corn corner couch coupon cow crab cradle crane crayon cream creek crest cricket crown crumb crust crystal cube cuff cup curtain cushion cylinder daisy dam dart date deer desk diamond disc dish disk dock dog doll dome donkey door dough dove drawer dress drill drum duck dune eagle ear earring easel egg elbow elm ember engine envelope eraser eye fabric face fan faucet feather fence fern ferry field fig film filter fin finger fish flag flame flap flask flea fleece flint float flock flour flower flute foam foil folder fork fort fossil fox frame frost fruit funnel fur fuse galaxy garage garden garlic gas gate gauze gear gem ghost gift ginger giraffe glass globe glove glue goat gold gong goose gown grain grape grass gravel gravy grid grill grip ground grove guard guitar gum gutter hair hall halo ham hammer hammock hand handle hanger harbor harp harvest hat hawk hay hazel head heart hedge heel helmet herb herd hinge hip hive hoe hog hole hollow holly home honey hood hoof hook hoop horn horse hose hotel hound house hut hyena ice icing icon idol igloo index ink inlet inn insect iron island ivory ivy jacket jade jaguar jam jar jaw jelly jersey jet jewel jig jog joint journal jug juice jumper jungle kayak keg kennel kernel kettle key kiosk kite kitten kiwi knee knife knob knot label lace ladder ladle lake lamb lamp lance land lane lantern lap laptop lard latch lattice lava lawn leaf leak leek leg lemon lens lens lever lichen lid lily limb lime linen link lion lip liquid list loaf loan lobster lock locker lodge log loom loop lot lotion lotus lounge louse lumber lump lunch lung lute lynx magnet mail mailbox mallet malt mango manor mantel map maple marble march mare mark marsh mask mast mat match meal medal melon memo menu mesh metal meter microphone middle milk mill mint mirror mist mitten moat model mold mole money monkey moon mop mortar moss moth motor mound mount mouse mouth mud muffin mug mule mural museum mushroom mustard nail napkin neck needle neon nest net newspaper nickel night node noodle nose note notebook nozzle nut oak oar oat ocean octopus odor office oil olive onion opera orchid ore organ otter oven owl ox oyster ozone pack packet pad paddle page pail paint pair palace palm pan panda panel pantry pants paper parcel parrot parsley pasta paste patch path patio patty paw pea peach peak peanut pear pearl pebble pecan pedal peel peg pelican pen pencil pepper perch petal petrol phone photo piano pickle pie pier pig pigeon pike pile pillow pilot pin pine pipe pistol pit pitch pizza plank plant plate platter plaza plum plume pod poem point poker polar pole pond pony pool poplar porch pork port poster pot potato pottery pouch powder prairie press pretzel price print prism prize probe prong prune puff pulp pulse pump pumpkin punch pupil puppy purse puzzle pyramid quail quarry quartz queen quilt quince quiver rabbit rack radar radio raft rag rail rain rake ram ramp ranch range rash rasp raven ray razor reed reef reel resin rice ridge rifle rim ring rink rinse river road robe robin robot rock rocket rod roll roller roof rook room root rope rose rotor row ruby rug ruler rump rung rush rust rye sack saddle sage sail salad salmon salt sand sandal satin sauce saucer sauna sausage saw scale scarf scatter scent scone scoop scope scorch score screen screw scroll seal seam seat seed segment sensor serum shade shadow shaft shark shawl sheep sheet shelf shell shield shift ship shirt shoe shop shore shovel shrub sign silk silt silver sink siren skate sketch ski skin skirt sky slab slate sled sleeve slice slide slime sling slipper slope slot sloth slug slush smoke snack snail snake snow soap sock soda sofa soil sole song soot soup south space spade span spark sparrow spear spice spike spill spine spiral spool spoon spore spot spray spring sprout spur square squid stable stack staff stage stair stake stalk stall stamp stand star starch state statue steam steel stem step stew stick stilt sting stock stone stool store stork storm story stove strap straw stream street string strip stroke stub stud stump sty sugar suit sum sun surf sushi swamp swan swarm sweat sweep swell swing switch sword syrup table tack taco tag tail talc talon tank tape tarp tart taste taxi tea teach teak teal team tear tent test text thaw theft theme thimble thread throne thumb ticket tide tie tiger tile till timber time tin tint tip tire tissue toast tobacco toe tofu toga token toll tomato tomb tone tongue tool tooth top torch torso tote touch tour towel tower town toy trace track tractor trade trail train trait tram trap trash tray treat tree trench trial trick trim trio trip trolley trout truck trunk tube tulip tuna tundra tunic tunnel turnip turtle tusk twig twin twine twist type unit urn vale valve van vapor vase vault veal veil vein velvet vent venue verb verse vest vial vice video view vine vinyl viola violet violin visor vista voice void vole volume vote vowel wafer waffle wage wagon waist wake walk wall walnut wand war ward ware warp wart wasp wash waste watch water wave wax web wedge weed week well west whale wharf wheat wheel whisk whistle wick width wig willow wilt winch wind window wine wing wink wire wish wisp wolf wombat wood wool word work worm wrap wreath wrench wrist yarn year yeast yell yew yoke yolk zebra zinc zone""".split()
FORMS = {
    "train": ("Assignment sheet", "Storage register", "Supply record", "Day ledger"),
    "dev": ("Visitor log", "Collection record", "Delivery record", "Inventory ledger"),
    "A": ("Desk register", "Parcel record", "Library log", "Morning inventory"),
    "B": ("Checkout ledger", "Item register", "Packing record", "Evening list"),
}
# Explicitly different question text and row formats across splits.
GRAMMAR = {
    "train": ("Person {k} has the", "Which item does Person {k} have?"),
    "dev": ("Guest {k} received the", "What did Guest {k} receive?"),
    "A": ("Visitor {k} collected the", "Which object did Visitor {k} collect?"),
    "B": ("Customer {k} chose the", "Which item did Customer {k} choose?"),
}


def write(path, obj):
    with path.open("xb") as fp:
        fp.write((json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False)+"\n").encode())


def generate(repo, tokenizer, model, target):
    old = repo / "research/observability-v1-8"
    sys.path.insert(0, str(old))
    spec = importlib.util.spec_from_file_location("previous_panels", old / "panels.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    with model.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == previous.MODEL_SHA256
    tok = previous.Tokenizer(tokenizer, model)
    excluded = previous.prior_token_ids()
    for name in previous.FILENAMES.values():
        book = json.loads((old / "panels" / name).read_bytes())
        excluded.update(book["candidates"])
    eligible = previous.eligible(tok, sorted(set(WORDS)), excluded)
    rng = random.Random(190001)
    rng.shuffle(eligible)
    assert len(eligible) >= 192
    out = {}
    hashes = {}
    for i, (split, seed) in enumerate(SEEDS.items()):
        rng = random.Random(seed)
        pool = eligible[48*i:48*i+48]
        rng.shuffle(pool)
        ids = list(range(110+i*200, 290+i*200))
        rng.shuffle(ids)
        book = {"split": split, "seed": seed, "groups": []}
        for g in range(SIZES[split]):
            keys = [str(x) for x in ids[2*g:2*g+2]]
            values = pool[2*g:2*g+2]
            fmt, ask = GRAMMAR[split]
            title = FORMS[split][g % 4]
            # Same question and status for either assignment; each chunk begins at an explicit boundary.
            queries = ["\n"+ask.format(k=k)+"\nAnswer: the" for k in keys]
            first_row = [fmt.format(k=k) for k in keys]
            candidates = values + rng.sample([v for v in pool if v not in values], 30)
            rng.shuffle(candidates)
            item = {"group":g, "family": title, "keys":keys, "words":values, "candidate_words":candidates,
                    "order": ([0,1] if g%2==0 else [1,0]), "prompts":{}, "queries":queries}
            for a in range(2):
                facts = [first_row[j]+" "+values[j^a]+"." for j in (0,1)]
                item["prompts"][str(a)] = {"single":title+":\n"+facts[0],
                    "crossed": title+":\n"+"\n".join(facts[j] for j in item["order"])}
            subjects = ("A bell rang", "A door opened", "Rain fell", "A light flashed", "A tram stopped", "Wind blew", "A cart rolled", "A clock ticked")
            places = ("outside", "nearby", "in town", "at noon", "at dusk", "at dawn")
            delays = [a+" "+b+"." for a in subjects for b in places]
            rng.shuffle(delays)
            item["delay_text"] = delays[:32]
            item["competing_text"] = fmt.format(k=str(900+g))+" "+next(v for v in pool if v not in candidates)+"."
            book["groups"].append(item)
        texts = set()
        for g in book["groups"]:
            texts.update(g["delay_text"]+[g["competing_text"]])
            for word in g["candidate_words"]: texts.add(" "+word)
            for row in g["prompts"].values():
                for text in row.values():
                    texts.add(text)
                    for q in g["queries"]:
                        texts.update((q,text+q))
                        for word in g["words"]: texts.add(text+q+" "+word)
        tok.fill(texts | {"."})
        for g in book["groups"]:
            g["values"] = [tok[" "+x][0] for x in g["words"]]
            g["candidates"] = [tok[" "+x][0] for x in g["candidate_words"]]
            g["questions"] = [tok[q] for q in g["queries"]]
            g["storage"] = {a:{t:tok[v] for t,v in row.items()} for a,row in g["prompts"].items()}
            g["pad"] = tok["."][0]
            g["unrelated"] = [list(tok[t]) for t in g["delay_text"]]
            g["competing"] = {}
            for d in (2,8,32):
                u, c = g["unrelated"][d-1], list(tok[g["competing_text"]])
                width = max(len(u),len(c))
                g["unrelated"][d-1] = u + [g["pad"]]*(width-len(u))
                g["competing"][str(d)] = c + [g["pad"]]*(width-len(c))
            assert all(not set(g["values"]).intersection(ch) for ch in g["unrelated"]+list(g["competing"].values()))
            assert len(set(g["candidates"])) == 32
            for q in g["queries"]:
                assert not set(g["candidates"]).intersection(tok[q])
                for row in g["prompts"].values():
                    for prompt in row.values():
                        assert tok[prompt+q] == tok[prompt]+tok[q]
                        for word in g["words"]:
                            assert tok[prompt+q+" "+word] == tok[prompt+q]+tok[" "+word]
            from collections import Counter
            assert Counter(g["storage"]["0"]["crossed"]) == Counter(g["storage"]["1"]["crossed"])
        out[split] = book
    target.mkdir(exist_ok=False, parents=True)
    for s,book in out.items():
        name = s+".json"
        write(target/name,book)
        hashes[name] = hashlib.sha256((target/name).read_bytes()).hexdigest()
    write(target/"sha256.json", hashes)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,default=HERE.parents[1])
    for arg in ("model","tokenizer","out"): parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    generate(args.repo.resolve(),args.tokenizer,args.model,args.out)
