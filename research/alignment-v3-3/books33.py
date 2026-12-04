"""Create fresh marked panels using the original GGUF vocabulary and grammar."""
import argparse
from pathlib import Path
import random
import re

from paths33 import HERE, RESEARCH, V32, V31, V30
import books32 as previous
import books30 as old

SEEDS = dict(A=331019, B=332033)
POOL_SEED = 330003
read, digest, record = old.read, old.digest, old.record
PROSE = """A paper kite drifted above the dunes
She rolled the dough on a floured board
The glass pitcher held fresh mint leaves
We tied the canoe to a cedar post
A sleepy tortoise rested beneath the fern
He wrote the address on a luggage tag
Four robins hopped along the garden fence
I traded my apple for a pear
Our librarian sorted the returned novels
The wind shook petals from the orchard
That wooden stool belongs in the pantry
She balanced a tray of teacups
The train crossed a narrow stone bridge
We heard a cricket behind the cupboard
My aunt keeps her recipes in a binder
The sail cast a shadow on the deck
A bat circled the empty bell tower
He brushed sand from his sandals
The potter pressed a pattern into clay
Their upstairs windows overlook the canal
We watched fog settle over the vineyard
A red wagon waited by the gate
My pencil rolled beneath the radiator
The florist trimmed each stem at an angle
She tucked the receipt into her wallet
I folded the linen over the basket
The orchestra paused between the movements
A lone sheep stood beside the brook
The children raced across the village square
He sprinkled cinnamon onto the oatmeal
Our path curved around a fallen oak
The craftsman sanded both edges smooth

I took a shortcut through the arcade
The baker measured flour with a scoop
We shared a bench near the fountain
A dragonfly landed on a lily pad
She hung the towels beside the sink
The carpenter fitted a brass handle
His envelope arrived without a stamp
We planted radishes in straight rows
A pocket watch chimed at midnight
The goats gathered around the trough
White sails dotted the distant horizon
The artist mixed two shades of green
A gull lifted a shell from the shallows
They stacked the empty crates by the stairs
The postman cycled past the bookshop
I put a bookmark between the pages
The waiter arranged napkins around the table
Her silver bracelet reflected the sunlight
The autumn fair begins next Friday
He copied the poem into his journal
The first snow covered the vineyard
We spotted a deer among the birches
A gust sent the curtains billowing
I wrapped the vase in soft cotton
The ferry carried bicycles and passengers
Our neighbors grow herbs on the balcony
She counted the candles on the cake
The little lizard darted under a rock
He carried the lantern into the barn
A leaf floated down the rain gutter
The dancers stepped forward in unison
The blackbird pecked at a ripe plum"""
LANG = dict(zip(SEEDS, (part.splitlines() for part in PROSE.split("\n\n")), strict=True))


def earlier():
    """Only pinned historical panel packages contribute exclusions."""
    for name in ("associative-v2", "interference-v2-1", "expression-v2-2", "reliable-v2-3",
                 "alignment-v2-4", "ordered-v2-5", "mutable-v2-6", V30.name, V31.name, V32.name):
        folder = RESEARCH / name / "panels"
        for file in sorted(folder.glob("*.json")):
            if file.name != "sha256.json":
                yield read(file)


def excluded():
    ids = previous.excluded()
    for name in previous.SEEDS:
        for roles in old.identities(read(V32 / "panels" / (name + ".json"))):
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
    """Use single-token codes beginning with a capital and containing a second capital."""
    avoid = set("ass bum sex drug war hate gun kill porn rape nazi shit hell fuck dick".split())
    labels, codes, pairs = [], [], []
    for i, s in enumerate(vocab):
        if i in banned or s[:1] != chr(288) or s[1:].lower() in avoid:
            continue
        if re.fullmatch("[A-Z][a-z]{2,3}", s[1:]):
            labels.append(i)
        if re.fullmatch("[A-Z][A-Za-z]{1,7}", s[1:]) and re.search("[A-Z]", s[2:]):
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
