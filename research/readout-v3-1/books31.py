"""Create fresh marked panels using the original GGUF vocabulary and grammar."""
import argparse
from pathlib import Path
import random
import re

from paths31 import HERE, V30
import books30 as old

SEEDS = dict(A=311021, B=312023)
POOL_SEED = 310003
read, digest, record = old.read, old.digest, old.record
PROSE = """Thin clouds drifted above the orchard
Hannah rinsed the sand from her shoes
The soup cooled near an open window
We folded the map along its creases
A robin hopped across the wet lawn
My uncle sharpened a yellow pencil
The final train arrives before midnight
She put a bookmark in the atlas
The class collected leaves for an album
We saved a seat by the aisle
Two cousins shared a slice of melon
A narrow footpath followed the river
The new curtains made the room brighter
I brushed the flour off my apron
Several cyclists waited at the crossing
The band rehearsed in an empty hall
Small shells lined the edge of the pool
The children traced shapes in the snow
Our neighbors grow basil on their balcony
The blue mug has a chipped handle
We listened to the rain on the roof
The museum opens early on weekends
My watch stopped during the concert
He carried the basket up the stairs
A patch of moss covered the stone
She stacked the bowls by the sink
The ferry passed a tiny island
The painter mixed two shades of green
We tied the loose end with string
The puppy curled up beside the heater
Three lamps lit the garden path
A folded towel cushioned the vase

The violin rested in its case
He waited for the kettle to boil
The baker weighed a handful of raisins
We hung the calendar above the desk
My sister chose a striped scarf
A flock of geese crossed the bay
The breeze rustled the newspaper pages
A silver spoon slipped into the bowl
The library has a sunny reading room
We spotted fresh tracks in the mud
A squirrel climbed the tall maple
The tables were ready for lunch
Their canoe glided under the bridge
I bought some peaches at the market
The guide pointed toward a distant ridge
She wrote the address on an envelope
A small bell rang across the valley
The first snow melted before noon
We counted steps on the winding trail
The gardeners filled a bucket with weeds
A red ribbon marked the last page
Our picnic ended just before sunset
The moon rose behind the water tower
She laid the blanket over the chair
The old clock keeps excellent time
We planted bulbs along the fence
The carpenter measured the wooden frame
A light mist settled over the harbor
The cat stretched beneath the table
His new boots squeaked on the floor
The post office stands opposite the park
My cousin drew a picture of the hills"""
LANG = dict(zip(SEEDS, (part.splitlines() for part in PROSE.split("\n\n")), strict=True))


def excluded():
    ids = old.excluded()
    for name in old.SEEDS:
        book = read(V30 / "panels" / (name + ".json"))
        for roles in old.identities(book):
            ids.update(roles)
    return ids


def pools(vocab, banned):
    """Use the same lexical filters as v3.0, with a new shuffle and smaller draw."""
    avoid = set("ass bum sex drug war hate gun kill porn rape nazi shit hell fuck dick".split())
    labels, codes, pairs = [], [], []
    for i, s in enumerate(vocab):
        if i in banned or s[:1] != chr(288) or s[1:].lower() in avoid:
            continue
        if re.fullmatch("[A-Z][a-z]{2,3}", s[1:]):
            labels.append(i)
        if re.fullmatch("[A-Z]{2,4}", s[1:]):
            codes.append(i)
    rng = random.Random(POOL_SEED)
    rng.shuffle(labels)
    rng.shuffle(codes)
    while len(pairs) < 12 * len(SEEDS):
        left = labels.pop()
        for j, right in enumerate(labels):
            if len(vocab[left]) == len(vocab[right]) and sum(
                    a != b for a, b in zip(vocab[left], vocab[right])) == 1:
                pairs.append((left, labels.pop(j)))
                break
    if len(labels) < 158 * len(SEEDS) or len(codes) < 301 * len(SEEDS):
        raise ValueError("Insufficient fresh role or answer identities")
    return iter(pairs), iter(labels), iter(codes)


def construct(split, markers, tok, pairs, labels, codes):
    """Match the marked A/B design exactly, including the original variant offsets."""
    rng = random.Random(SEEDS[split])
    book = dict(split=split, seed=SEEDS[split], markers=markers, groups=[], competitors=[],
                language=[dict(text=s, ids=tok[s]) for s in LANG[split]])
    for i in range(61):
        book["competitors"].append(dict(K=next(labels), R=next(labels), A=[next(codes)], variant=i%8))
    for j in range(12):
        k, other = next(pairs)
        r = next(labels)
        v = (0, 3, 5, 6, 7, 4, 2, 1, 1, 2, 4, 7)[j] ^ {"A": 2, "B": 3}[split]
        g = dict(group=j, K=k, J=other, R=r, T=next(labels), absent=next(labels), variant=v,
                 delay_order=rng.sample(range(61), 32))
        length, u, x = 1+j%4, 1+(j//4+j)%4, 1+(j+1)%4
        lengths = (length, length, 5-length, 5-length, u, u, x, x)
        for field, size in zip(old.ANSWERS, lengths, strict=True):
            g[field] = [next(codes) for _ in range(size)]
        if length > 1 and j//4 != 1:
            g["B"][0] = g["A"][0]
        if length > 2:
            g["A"][-2] = g["A"][0]
            g["B"][-2] = g["B"][0]
        q = record(book, k, r, (), v ^ 5)["ids"]
        g["ambiguous"] = q + record(book, other, r, (), v ^ 2)["ids"]
        invalid = (g["A"]*5)[:5]
        rec = record(book, k, r, invalid[:4], v)
        i = rec["value"][-1]+1
        g["invalid"] = rec["ids"][:i] + invalid[4:] + rec["ids"][i:]
        g["irrelevant"] = markers["ignore"] + q
        book["groups"].append(g)
    return book


def build(model, tokenizer, out):
    if out.exists():
        raise FileExistsError(out)
    inherited = old.previous.inherited().previous
    if digest(tokenizer) != old.previous.TOKENIZER_SHA256 or digest(model) != inherited.older.MODEL_SHA256:
        raise ValueError("Require the pinned tokenizer and GGUF")
    tok = inherited.older.Tokenizer(tokenizer, model)
    markers = old.build_markers(tok)
    prose = [s for lines in LANG.values() for s in lines]
    tok.fill(prose)
    banned = excluded() | old.literals(markers) | {t for s in prose for t in tok[s]}
    vocab = old.lexical(model)
    sources = pools(vocab, banned)
    books = {name: construct(name, markers, tok, *sources) for name in SEEDS}
    old.check_rendering(books, vocab, tok)
    out.mkdir(parents=True, exist_ok=False)
    for name, book in books.items():
        inherited.old.dump(out/(name+".json"), book)
    inherited.old.dump(out/"sha256.json", {p.name: digest(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "tokenizer", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    build(args.model, args.tokenizer, args.out)
