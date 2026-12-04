"""Create fresh marked panels using the original GGUF vocabulary and grammar."""
import argparse
from pathlib import Path
import random
import re

from paths32 import HERE, RESEARCH, V31, V30
import books31 as previous
import books30 as old

SEEDS = dict(A=321019, B=322033)
POOL_SEED = 320003
read, digest, record = old.read, old.digest, old.record
PROSE = """A wren sang outside the kitchen door
We found a marble behind the sofa
The gardener swept gravel from the steps
I set my alarm for sunrise
Each envelope contained a small postcard
The baby reached for her rattle
We borrowed a ladder from our neighbor
A soft breeze lifted the curtain
Two passengers carried matching umbrellas
The actors bowed at the end
She labeled the jars with blue ink
The twins built a fort from cushions
We packed a thermos of hot cider
A smooth pebble slipped through my fingers
He threaded the needle by the window
The drummer tapped a steady rhythm
Our cabin faced a quiet inlet
The kettle warmed on the stove
His backpack held a spare sweater
An owl perched on a wooden post
I squeezed a lemon over the fish
The last visitor signed the guest book
The waiter brought a clean fork
She watered the seedlings before breakfast
Several swans floated near the reeds
Our teacher sketched a circle in chalk
A small wave rocked the dinghy
We heard the rumble of distant thunder
I keep spare buttons in a tin
Her scarf caught on a twig
The runner slowed to a walk
Two sparrows landed on the railing

A violinist tuned her strings backstage
The bakery sells fresh rolls on Sundays
We watched a snail cross the pavement
I rinsed the berries in cold water
The puppy chased a floating leaf
He drew a sailboat on the napkin
His red umbrella dripped on the mat
Our guide handed us a printed map
A brown rabbit vanished into the hedge
The cook grated cheese over the pasta
My brother brought a deck of cards
Three lanterns glowed inside the tent
I wiped the dust from the shelf
The clouds parted after the shower
We wrapped the gift in tissue paper
She found a feather on the porch
The dog slept at the foot of the bed
A violin melody filled the courtyard
The coach blew a whistle at halftime
We sat beneath a flowering cherry tree
The little boat reached the dock
An old photograph hung above the piano
I tucked a note inside the book
The new rug softened our footsteps
Our first tomato ripened in July
We saw a rainbow over the meadow
He mended the tear in his sleeve
The bicycle stood beside a brick wall
A yellow butterfly settled on the daisies
We stored the blankets in a chest
A striped kitten followed the mail carrier
She carried the folded quilts upstairs"""
LANG = dict(zip(SEEDS, (part.splitlines() for part in PROSE.split("\n\n")), strict=True))


def earlier():
    """Only pinned historical panel packages contribute exclusions."""
    for name in ("associative-v2", "interference-v2-1", "expression-v2-2", "reliable-v2-3",
                 "alignment-v2-4", "ordered-v2-5", "mutable-v2-6", V30.name, V31.name):
        folder = RESEARCH / name / "panels"
        for file in sorted(folder.glob("*.json")):
            if file.name != "sha256.json":
                yield read(file)


def excluded():
    ids = previous.excluded()
    for name in previous.SEEDS:
        for roles in old.identities(read(V31 / "panels" / (name + ".json"))):
            ids.update(roles)
    for book in earlier():
        for row in book.get("language", []):
            ids.update(row["ids"])
        if "markers" in book:
            def tokens(value):
                if type(value) is int:
                    ids.add(value)
                elif isinstance(value, dict):
                    for x in value.values():
                        tokens(x)
                elif isinstance(value, list):
                    for x in value:
                        tokens(x)
            tokens(book["markers"])
    return ids


def pools(vocab, banned):
    """Retain single-token labels. Extend uppercase codes to six letters for fresh IDs."""
    avoid = set("ass bum sex drug war hate gun kill porn rape nazi shit hell fuck dick".split())
    labels, codes, pairs = [], [], []
    for i, s in enumerate(vocab):
        if i in banned or s[:1] != chr(288) or s[1:].lower() in avoid:
            continue
        if re.fullmatch("[A-Z][a-z]{2,3}", s[1:]):
            labels.append(i)
        if re.fullmatch("[A-Z]{2,6}", s[1:]):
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
    known = {tuple(r["ids"][:-1]) for b in earlier() for r in b.get("language", [])}
    prefixes = {tuple(tok[s][:-1]) for s in prose}
    if len(prefixes) != 64 or not prefixes.isdisjoint(known):
        raise ValueError("Repeated ordinary prefix")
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
