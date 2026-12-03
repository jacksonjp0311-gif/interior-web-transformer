"""Build v2.5 synthetic records using only the pinned tokenizer, before any model scoring."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import random

from paths25 import HERE, V24
import panels24 as previous

SIZES = {"train":64, "dev":16, "A":12, "B":12, "extraA":8, "extraB":8}
SEEDS = {s:250071 + 1000*i for i,s in enumerate(SIZES,1)}
WORDS = (("owner","field","value"), ("user","slot","entry"))
MARKERS = {item for row in WORDS for item in row} | {"today","archived","recorded","find"}
PUNCTUATION = dict(zip(SIZES, "!,. :;?".replace(" ",""), strict=True))
GRID = tuple(product((0,1),repeat=3))

# New authored next-token probes. No answer choices or synthetic record metadata.
PROSE = """The piano stood beside the stairs
A bunch of grapes rested on the counter
The astronaut watched Earth drift into view
Her scarf caught on the rusty latch
The road curved around a small orchard
My younger brother brought his violin
They took a shortcut through the woods
The farmer filled a pail with water
A small sail appeared on the horizon
He polished the table with a cloth
The city hired a new librarian
At noon the clouds began to clear
The runners stopped for a short rest
Every passenger carried a small bag
Their favorite trail follows the river
She sketched the view from her window
The school play opens next week
A soft towel lay on the bench
Her bicycle leaned against the wall
We could hear the train approaching
The children drew circles in the sand
His watch was running five minutes late
The path became narrow near the bridge
Fresh bread filled the room with warmth
Their bus stopped across the street
She bought a dozen yellow flowers
The quiet room was full of books
He found his keys under the sofa
The bees returned to their wooden hive
At night the old clock glows
The teacher read a poem aloud
We saved the last slice for lunch

Dawn brought a blanket of fog
The conductor raised a steady hand
They repaired a hole in the fence
Grandma taught us how to sew
The porch faces the rising sun
A yellow cab waited by the curb
The pottery class meets every Friday
I watched the shadows grow longer
The last grape rolled off the plate
A candle flickered near the door
Their garden produced several large pumpkins
The captain lowered the anchor slowly
We planted herbs outside the kitchen
He folded a map into quarters
A faint rainbow crossed the valley
The path leads directly to the museum
We made a list before shopping
The painter cleaned her brushes carefully
A young dog slept on the carpet
They shared a bowl of soup
A long line formed outside the theater
He left his jacket at the office
The faucet dripped through the night
The blanket covered a sleeping child
Morning traffic moved at a steady pace
We crossed the river by ferry
She watered the plant after breakfast
The camera captured a striking image
The car needed a new battery
He mailed the package on Monday
A turtle rested on a rock
The audience clapped for several minutes

Their cabin stood beside a stream
The baker rolled the dough flat
A warm glow spread across the sky
She wrapped the vase in paper
He hurried down the empty hallway
The orchard was ready for harvest
The bus climbed the steep hill
My cousin lives near the coast
There was frost on the windshield
The flag moved gently in the breeze
Our team practiced before the game
They followed the signs toward downtown
A little bell rang above the entrance
I left the tickets on my desk
The sparrow carried a thin twig
Their suitcase barely fit in the trunk
The boat glided over calm water
A clean towel hung from a hook
The moon appeared behind a cloud
She fastened her coat before leaving
The committee met on Tuesday morning
A brass handle opened the drawer
Her voice sounded clear on the phone
He washed the apples in the sink
Two dancers stepped onto the stage
The store closes at six on Sundays
A breeze stirred the curtains upstairs
The dog curled up beside the fireplace
She signed the bottom of the form
Fresh snow covered the mountain peaks
They decided to travel by rail
The music grew quieter at the end

We packed a picnic for the beach
An old elm shaded the driveway
His letter arrived three days early
The top shelf held several jars
She walked along the edge of the pond
The workshop smelled of fresh paint
A train whistle echoed in the distance
The coach handed out clean uniforms
The evening sky turned bright orange
We watched a pair of ducks swim
The gardener wore a wide hat
Her book fell open at the middle
He ordered tea without any sugar
The storm passed before dawn
They waited near the information desk
A wooden spoon stirred the sauce
The shoes were muddy after the walk
Her train left from the central station
The orchestra played a gentle melody
He filled his notebook with sketches
A family of rabbits crossed the lawn
The elevator stopped on the fourth floor
We met our neighbors at the market
A carpenter measured the door frame
The children collected shells at low tide
They served dinner on the terrace
The mechanic checked the tire pressure
I set the alarm for seven
The old bridge spans a narrow gorge
He rested his elbows on the table
We heard laughter from the next room
A flock of birds flew overhead

The farmer gathered eggs before sunrise
A young musician played the cello
She found a coin in the laundry
We walked into the crowded square
Tiny footprints crossed the fresh snow
The street was quiet after midnight
A bus pulled up beside the station
The floor creaked beneath his feet
The shop displayed handmade wooden toys
We sailed past the lighthouse at dusk
A glass of milk stood on the tray
He tied a knot in the string
Their luggage arrived on the next flight
Her glasses slipped down her nose
The ceiling fan turned very slowly
She waited for the kettle to boil
The creek ran through a shallow canyon
A thick curtain blocked the sunlight
He took his umbrella to work
We spotted a deer near the lake
The recipe calls for melted butter
A long shadow stretched across the patio
The football team gathered in a circle
My neighbor planted roses last spring
Several boats remained in the harbor
The students visited the science center
A cat balanced on the garden fence
She took a photo of the waterfall
I refilled the bird feeder yesterday
The sand felt warm underfoot
They checked the schedule before departure
A tall tree stood behind the barn

A row of bicycles lined the path
The sweater shrank in the wash
My friend brought a basket of fruit
We heard distant thunder before dinner
The library offered free evening classes
She placed a bookmark between the pages
A gentle slope led to the shore
He carefully peeled a ripe banana
The new curtains matched the carpet
Several hikers rested near the summit
A small stream flowed beneath the road
The concert began exactly on time
The hotel room overlooked the park
Her kitten played with a ball of yarn
We put the leftovers in the refrigerator
A gust of wind lifted his hat
The clerk counted out the change
The soup simmered on the stove
He pulled the wagon up the hill
We ate fresh berries with cream
The owl watched from a high branch
A stone wall surrounded the courtyard
Her grandson drew a picture of home
The sun disappeared behind the hills
They carried the boxes into the garage
The workshop lasted about two hours
Our tickets included a guided tour
She gently closed the piano lid
A snail crawled across the sidewalk
I hung my coat in the closet
The room grew warmer by afternoon
The classroom filled with excited voices"""
LANG = dict(zip(SIZES, (block.splitlines() for block in PROSE.split("\n\n")), strict=True))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def old_answer_ids():
    return {token for s in ("train","dev","A","B")
            for group in json.loads((V24/"panels"/f"{s}.json").read_bytes())["groups"]
            for token in group["candidates"]}


def make_record(key, relation, value, variant, extra):
    """Field names give a relative role cue. No index is fixed across all variants."""
    k, v, w = variant
    km, rm, vm = WORDS[w]
    parts = []
    if extra:
        parts.append(("recorded" if w else "archived") if value else "find")
    for marker, word in ((rm,relation),(km,key)) if k else ((km,key),(rm,relation)):
        parts.extend((marker,word))
    if value and v == 0:
        parts.append("today")
    parts.append(vm)
    first = len(parts)
    parts.extend(value)
    if value and v:
        parts.append("today")
    return dict(text=" "+" ".join(parts), key=parts.index(km)+1, relation=parts.index(rm)+1,
                value=list(range(first,first+len(value))))


def records(book):
    yield from book["competitors"]
    for g in book["groups"]:
        yield g["absent"]
        if "other" in g:
            yield from g["other"].values()
        for cell in g["variants"]:
            yield from cell["questions"]
            for pair in cell["facts"].values():
                yield from pair


def construct(split, keys, relations, words, tok):
    rng = random.Random(SEEDS[split])
    extra = split.startswith("extra")
    book = dict(split=split, seed=SEEDS[split], groups=[],
                language=[dict(text=t,ids=tok[t]) for t in LANG[split]])
    def make(key, rel, value, combo):
        return make_record(key, rel, value, combo, extra)
    book["competitors"] = [make(next(keys),relations[i%4],[next(words)],GRID[i%8]) for i in range(32)]
    for j in range(SIZES[split]):
        length = j%4+1
        pair = [next(keys), next(keys)]
        rel = rng.choice(relations)
        values = [[next(words) for _ in range(length)] for _ in range(2)]
        # Different final words keep whole-sequence discrimination meaningful.
        if length >= 2 and j//4%2 == 0:
            values[1][0] = values[0][0]
        if length >= 3:
            values[0][-2] = values[0][0]
            values[1][-2] = PUNCTUATION[split]
        if length == 4 and j//4%2 == 1:
            values[1][1] = values[1][0]
        group = dict(group=j,length=length,values=[[tok[" "+w][0] for w in val] for val in values],
                     variants=[], order=rng.sample([0,1],2),delay_order=rng.sample(range(32),32),
                     absent=make(next(keys),rel,[],GRID[0]))
        for combo in GRID:
            fact = {str(a):[make(pair[q],rel,values[q^a],combo) for q in range(2)] for a in (0,1)}
            group["variants"].append(dict(key_pos=combo[0],value_pos=combo[1],wording=combo[2],
                                          facts=fact,questions=[make(k,rel,[],combo) for k in pair]))
        if extra:
            alt = rng.choice([r for r in relations if r != rel])
            group["other"] = dict(fact=make(pair[0],alt,values[1],GRID[0]),question=make(pair[0],alt,[],GRID[0]))
        book["groups"].append(group)
    return book


def build(model, tokenizer, dest):
    if digest(model) != previous.older.MODEL_SHA256:
        raise ValueError("Expected the pinned v2.4 tokenizer model")
    tok = previous.older.Tokenizer(tokenizer,model)
    base = set(previous.old.panels19.WORDS + previous.old.EXTRA + previous.EXTRA)
    aliases = set(previous.older.NAMES) | {w.capitalize() for w in base}
    vocab = base | aliases | MARKERS | set(PUNCTUATION.values())
    tok.fill([" "+w for w in vocab] + [t for b in LANG.values() for t in b])
    for w in MARKERS | set(PUNCTUATION.values()):
        if len(tok[" "+w]) != 1:
            raise ValueError("Expected a one-token field marker")
    forbidden = old_answer_ids() | {tok[" "+w][0] for w in MARKERS}
    forbidden.update(t for lines in LANG.values() for line in lines for t in tok[line])
    def pool(words):
        result = []
        for w in sorted(words):
            ids = tok[" "+w]
            if len(ids)==1 and ids[0] not in forbidden and w.isalpha():
                result.append(w)
                forbidden.add(ids[0])
        return result
    labels = pool(aliases)
    choices = pool(base)
    rng = random.Random(250003)
    rng.shuffle(labels)
    rng.shuffle(choices)
    names, words = iter(labels), iter(choices)
    books = {s:construct(s,names,[next(words) for _ in range(4)],words,tok) for s in SIZES}
    current = [r for book in books.values() for r in records(book)]
    tok.fill(r["text"] for r in current)
    for rec in current:
        rec["ids"] = tok[rec["text"]]
        if rec["ids"] != [tok[" "+w][0] for w in rec["text"].split()]:
            raise ValueError("Field tokenization mismatch")
    # Verify that the same space-prefixed answer tokens continue each prompt.
    joined = {}
    for book in books.values():
        for group in book["groups"]:
            for variant in group["variants"]:
                for q,prompt in enumerate(variant["questions"]):
                    for facts in variant["facts"].values():
                        f = facts[q]
                        spans = [f["text"].split()[p] for p in f["value"]]
                        joined[prompt["text"]+" "+" ".join(spans)] = prompt["ids"]+[f["ids"][p] for p in f["value"]]
    tok.fill(joined)
    if any(tok[t] != expected for t,expected in joined.items()):
        raise ValueError("Query continuation tokenization mismatch")
    dest.mkdir(parents=True,exist_ok=False)
    for name,b in books.items():
        previous.old.dump(dest/f"{name}.json",b)
    previous.old.dump(dest/"sha256.json",{p.name:digest(p) for p in sorted(dest.glob("*.json"))})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("model","tokenizer","out"):
        parser.add_argument("--"+flag,required=True,type=Path)
    args=parser.parse_args()
    build(args.model,args.tokenizer,args.out)
