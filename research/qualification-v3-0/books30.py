"""Create v3.0 split books from authored grammar and a local, pinned tokenizer."""
import argparse
import json
from pathlib import Path
import random
import re
import struct
import sys


HERE = Path(__file__).resolve().parent
V26 = HERE.parent / "mutable-v2-6"
if str(V26) not in sys.path:
    sys.path.append(str(V26))
import panels26 as previous

SEEDS = dict(train=300041, dev=300997, A=301021, B=302023, naturalA=303053, naturalB=304069)
ROLES, ANSWERS = previous.ROLES, previous.ANSWERS
record = previous.record
digest = previous.digest
IGNORE = " Ignore this request."
SENTENCES = dict(
    store=(" The{relation} label for{key} now reads{value}.",
           " For{key}, the{relation} label is{value}.",
           " Please use{value} as the{relation} label for{key}.",
           " Correction: assign{key} the label{value} under{relation}."),
    query=(" What is the{relation} label for{key}?",
           " Which label does{key} use for{relation}?",
           " For{key}, can you recall the{relation} label?",
           " In the{relation} category, what label belongs to{key}?"),
    ambiguous=(" Which label applies to{key} or{other} in the{relation} category?",))
PROSE = """A sparrow landed on a garden post
A breeze lifted the edge of our picnic blanket
The oranges ripened during the winter
The wooden pencil rolled under her desk
We stopped for breakfast at the bakery
I always keep a spare pair of socks
We borrowed two chairs from the neighbors
She packed the crayons into a box
Our bus passed a field of cows
We crossed the square before sunset
I heard the bells in the distance
My grandmother wore a little straw hat
He checked the pressure in each tire
Three candles lit the dining room
The pages felt smooth under her fingers
Our friends stayed until the end

A drop of rain fell on my shoulder
The lantern hung beside a narrow path
A kettle was boiling on the stove
They drove home across the valley
The next bus arrives in ten minutes
They tied the canoe to a tree
A pair of shoes stood by the stairs
We opened all the windows at dawn
The boat sailed beyond the lighthouse
The lamp turned off at midnight
We peeled the potatoes for dinner
A gray cloud floated above the houses
They sat along the edge of the pond
He stuffed the letter into his bag
The station is two blocks away
Her dress had a bright yellow collar

I walked the dog before breakfast
The attic smelled of cedar and dust
A family of ducks crossed the footpath
We drew a map of our neighborhood
A few tiny stars appeared overhead
The laundry dried on the balcony
I poured a glass of cold water
The children left their boots by the door
We watched the fox from the porch
She kept her sewing kit in a drawer
The ferry left the harbor at noon
Our classroom has four tall windows
The line at the ticket office grew longer
His uncle plays the violin on Sundays
They painted the fence a pale green
The gardener noticed a broken branch
Her favorite mug had a chipped handle
A small plane circled the village
The tide covered the flat stones
She sliced an apple into thin pieces
The water in the fountain was clear
A large spoon rested in the pot
He made a puzzle from an old picture
We placed the vase between two lamps
The concert began with a familiar tune
A drop of ink fell on the paper
Our neighbor raised a flock of chickens
Their visit lasted for three days
A bright star shone above the hill
They carried the canoe down to the shore
The dog curled up near the fireplace
She switched off the light before leaving

The bowl of soup was still warm
I found a coin under the cushion
He chose a postcard from the rack
The clouds broke up in the afternoon
An empty chair stood near the stage
We shared a loaf at the picnic
The cat slept in a patch of sunlight
She spread the dough across the tray
The breeze carried the scent of roses
His sister borrowed a book about birds
A team of volunteers cleaned the park
We gathered pine cones after the storm
He put the groceries on the shelf
The wheels squeaked as the cart turned
I sat behind a family of four
The cafeteria serves hot meals at lunch
A dark line stretched across the horizon
The newspaper arrived before the rain
She pinned the drawing to the board
A rabbit vanished into a hedgerow
We played cards on the long journey
A stream ran through the orchard
The boy balanced a ball on his finger
Their picnic basket was full of fruit
She marked the page with a ribbon
He parked beside the old stone gate
The baker covered the dough with a towel
I watched a squirrel climb the oak
The rain ended before we reached home
A cyclist passed us on the left
She adjusted the mirror above the sink
They took the elevator to the lobby

An empty canoe floated near the bank
The heat softened the butter on the plate
Every autumn we rake the fallen leaves
A family of swans glided past the pier
The morning sun warmed the kitchen floor
I practiced the melody on my guitar
We found a smooth shell on the beach
The bakery sells bread by the loaf
I keep my receipts in an envelope
The tailor measured the length of each sleeve
The puppy waited beside its bowl
We bought the tickets a month in advance
An owl called from behind the barn
She brushed the flour from her apron
My coat hung on a wooden peg
We followed the path toward the hills
The market closed early on Saturday
We picked cherries from the lower branches
The school bus stopped at the corner
We heard footsteps in the next room
My friend taught me a new song
The children collected bottles for recycling
A white cloud drifted across the moon
The cakes cooled on a metal rack
We stacked the empty boxes in the garage
He tied a blue string around the parcel
They carried a lantern through the garden
Morning light reached the far wall
A dusty bicycle leaned against the shed
I changed the sheets on the bed
We toasted the bread until it turned brown
The little girl took her first steps

The desk faced a row of tall trees
I moved the clock closer to the window
We stopped under a wide stone arch
A thin trail of smoke rose from the roof
Those pears are ready to eat
She stirred some sugar into her tea
His hand rested on the back of the chair
The lake was calm after the storm
A rusty bell hung over the entrance
Her shoes left prints in the wet sand
The museum opens at ten each morning
We took the path behind the chapel
She folded her glasses into their case
They waited for the bread to rise
He watched the water flow over the rocks
She spread a clean sheet on the grass
He turned the handle of the umbrella
The play ended with a short dance
We cut the cake into small squares
The sound of laughter filled the hallway
He drew the curtains to block the sun
A truck pulled into the empty lot
I counted the steps to the attic
We shared our table with two visitors
The yellow scarf fell from the hook
The bright lights went out one by one
My brother picked up a few groceries
The apples tasted sweet after the frost
She left the keys beside a notebook
They sang along with the radio
The kite soared above the playground
A small bridge linked the two paths"""
LANG = dict(zip(SEEDS, (p.splitlines() for p in PROSE.split("\n\n")), strict=True))


def read(p):
    return json.loads(p.read_bytes())


def identities(book):
    labels = [g[k] for g in book["groups"] for k in ROLES]
    answers = [t for g in book["groups"] for k in ANSWERS for t in g[k]]
    for c in book["competitors"]:
        labels.extend((c["K"], c["R"]))
        answers.extend(c["A"])
    return labels, answers


def excluded():
    """Inherited v2.5 identities, earlier candidates, and all v2.6 role identities."""
    old = previous.inherited().previous.older
    seen = previous.excluded() | old.prior_token_ids()
    for name in old.FILENAMES.values():
        seen.update(read(old.HERE/"panels"/name)["candidates"])
    for version in ("causal-v1-9", "associative-v2", "interference-v2-1", "expression-v2-2", "reliable-v2-3"):
        for name in ("train", "dev", "A", "B"):
            for g in read(HERE.parent/version/"panels"/(name+".json"))["groups"]:
                seen.update(g["candidates"])
    for name in previous.SEEDS:
        for ids in identities(read(V26/"panels"/(name+".json"))):
            seen.update(ids)
    return seen


def render(pattern, **items):
    coords = dict(value=[])
    ids = []
    for part in pattern:
        if isinstance(part, list):
            ids.extend(part)
        elif part == "value":
            coords[part] = list(range(len(ids), len(ids)+len(items[part])))
            ids.extend(items[part])
        else:
            coords[part] = len(ids)
            ids.append(items[part])
    return dict(ids=ids, **coords)


def natural(book, key, relation, value=(), variant=0):
    """Scoring annotations are separate from the rendered current input."""
    if not 0 <= len(value) <= 4 or type(variant) is not int or not 0 <= variant < 8:
        raise ValueError("Expected a registered layout and at most four observed tokens")
    patterns = book["markers"]["nl"]["store" if value else "query"]
    return render(patterns[variant % len(patterns)], key=key, relation=relation, value=value)


def build_markers(tok):
    words = {" "+w for triple in previous.FIELDS for w in triple} | {" today", IGNORE}
    chunks = {k: [re.split(r"\{(\w+)\}", s) for s in sentences] for k, sentences in SENTENCES.items()}
    words.update(lit for patterns in chunks.values() for pattern in patterns for lit in pattern[::2])
    tok.fill(words)
    if any(len(tok[s]) != 1 for s in words if s in {" "+w for x in previous.FIELDS for w in x} | {" today"}):
        raise ValueError("Wrong marker width")
    nl = {k: [[tok[p] if i%2 == 0 else p for i, p in enumerate(pattern)] for pattern in patterns]
          for k, patterns in chunks.items()}
    return dict(fields=[[tok[" "+x][0] for x in triple] for triple in previous.FIELDS],
                today=tok[" today"][0], store=[[], []], query=[[], []], nl=nl, ignore=tok[IGNORE])


def literals(markers):
    result = {markers["today"], *markers["ignore"]}
    result.update(t for row in markers["fields"] for t in row)
    result.update(t for patterns in markers["nl"].values() for row in patterns
                  for part in row if isinstance(part, list) for t in part)
    return result


def lexical(model):
    """Read just the vocabulary section of the pinned little-endian GGUF v3 header."""
    with model.open("rb") as inp:
        def number(fmt):
            return struct.unpack("<"+fmt, inp.read(struct.calcsize("<"+fmt)))[0]

        def string():
            return inp.read(number("Q")).decode("utf8")

        def skip(kind):
            if kind == 8:
                inp.seek(number("Q"), 1)
            elif kind == 9:
                child, count = number("I"), number("Q")
                for _ in range(count):
                    skip(child)
            else:
                inp.seek(struct.calcsize("<"+"BbHhIif?xxQqd"[kind]), 1)

        if inp.read(4) != b"GGUF" or number("I") != 3:
            raise ValueError("Requires a v3 GGUF")
        _, count = number("Q"), number("Q")
        for _ in range(count):
            name, kind = string(), number("I")
            if name == "tokenizer.ggml.tokens":
                if kind != 9 or number("I") != 8:
                    raise ValueError("Unexpected vocabulary format")
                return [string() for _ in range(number("Q"))]
            skip(kind)
    raise ValueError("Missing tokenizer vocabulary")


def pools(vocab, banned):
    """Draw code-like labels from available single-token vocabulary only."""
    pairs, labels, codes = [], [], []
    avoid = {'ass','bum','sex','drug','war','hate','gun','kill','porn','rape','nazi','shit','hell','fuck','dick'}
    for i, s in enumerate(vocab):
        if i in banned or s[:1] != chr(288) or s[1:].lower() in avoid:
            continue
        if re.fullmatch("[A-Z][a-z]{2,3}", s[1:]):
            labels.append(i)
        if re.fullmatch("[A-Z]{2,4}", s[1:]):
            codes.append(i)
    rng = random.Random(300003)
    rng.shuffle(labels)
    rng.shuffle(codes)
    # Pick 72 disjoint, one-character-apart code names for the two queried keys.
    while len(pairs) < len(SEEDS)*12:
        left = labels.pop()
        for j, right in enumerate(labels):
            if len(vocab[left]) == len(vocab[right]) and sum(
                    a != b for a, b in zip(vocab[left], vocab[right])) == 1:
                pairs.append((left, labels.pop(j)))
                break
        else:
            continue
    if len(labels) < len(SEEDS)*158 or len(codes) < len(SEEDS)*301:
        raise ValueError(f"Insufficient synthetic vocabulary: {len(labels)} labels, {len(codes)} codes")
    return iter(pairs), iter(labels), iter(codes)


def construct(split, markers, tok, pairs, labels, codes):
    rng = random.Random(SEEDS[split])
    nl = split.startswith("natural")
    make = natural if nl else record
    book = dict(split=split, seed=SEEDS[split], markers=markers, groups=[], competitors=[],
                language=[dict(text=s, ids=tok[s]) for s in LANG[split]])
    for i in range(61):
        book["competitors"].append(dict(K=next(labels), R=next(labels), A=[next(codes)], variant=i%8))
    for j in range(12):
        k, other = next(pairs)
        r = next(labels)
        v = (0, 3, 5, 6, 7, 4, 2, 1, 1, 2, 4, 7)[j] ^ list(SEEDS).index(split)
        g = dict(group=j, K=k, J=other, R=r, T=next(labels), absent=next(labels), variant=v,
                 delay_order=rng.sample(range(61), 32))
        length, u, x = 1+j%4, 1+(j//4+j)%4, 1+(j+1)%4
        lengths = (length, length, 5-length, 5-length, u, u, x, x)
        for label, size in zip(ANSWERS, lengths, strict=True):
            g[label] = [next(codes) for _ in range(size)]
        if length > 1 and j//4 != 1:
            g["B"][0] = g["A"][0]
        if length > 2:
            g["A"][-2] = g["A"][0]
            g["B"][-2] = g["B"][0]
        q = make(book, k, r, (), v ^ 5)["ids"]
        invalid = (g["A"]*5)[:5]
        if nl:
            g["ambiguous"] = render(markers["nl"]["ambiguous"][0], key=k, other=other, relation=r)["ids"]
            g["invalid"] = render(markers["nl"]["store"][v%4], key=k, relation=r, value=invalid)["ids"]
        else:
            g["ambiguous"] = q + make(book, other, r, (), v ^ 2)["ids"]
            x = record(book, k, r, invalid[:4], v)
            i = x["value"][-1]+1
            g["invalid"] = x["ids"][:i] + invalid[4:] + x["ids"][i:]
        g["irrelevant"] = markers["ignore"] + q
        book["groups"].append(g)
    return book


def check_rendering(books, vocab, tok):
    probes = {}
    for name, b in books.items():
        make = natural if name.startswith("natural") else record
        def include(ids):
            text = "".join(vocab[i].replace(chr(288), " ") for i in ids)
            if probes.setdefault(text, ids) != ids:
                raise ValueError("Non-unique rendering")
        for g in b["groups"] + b["competitors"]:
            options = [(g["K"],g["R"],g["A"])]
            if "J" in g:
                for field in ("ambiguous","irrelevant","invalid"):
                    include(g[field])
                options.extend((g["K"],g["R"],g[f]) for f in ("B","C","E"))
                options.extend((g["J"],g["R"],g[f]) for f in ("U","D"))
                options.extend((g["K"],g["T"],g[f]) for f in ("X","Y"))
                options.extend([(g["absent"],g["R"],[]),(g["K"],g["R"],[g["J"]]),
                                (g["J"],g["T"],g["X"]),(g["J"],g["T"],g["Y"])])
            for key, relation, value in options:
                for v in range(4 if name.startswith("natural") else 8):
                    question = make(b, key, relation, (), v)["ids"]
                    include(question)
                    include(make(b, key, relation, value, v)["ids"])
                    include(question+list(value))
    tok.fill(probes)
    if any(tok[t] != ids for t, ids in probes.items()):
        raise ValueError("Failed native tokenizer round trip")


def build(model, tokenizer, out):
    old = previous.inherited()
    if digest(tokenizer) != previous.TOKENIZER_SHA256 or digest(model) != old.previous.older.MODEL_SHA256:
        raise ValueError("Require the pinned tokenizer and GGUF")
    tok = old.previous.older.Tokenizer(tokenizer, model)
    markers = build_markers(tok)
    prose = [s for lines in LANG.values() for s in lines]
    tok.fill(prose)
    banned = excluded() | literals(markers) | {t for s in prose for t in tok[s]}
    vocab = lexical(model)
    sources = pools(vocab, banned)
    books = {name: construct(name, markers, tok, *sources) for name in SEEDS}
    check_rendering(books, vocab, tok)
    out.mkdir(parents=True, exist_ok=False)
    for name, book in books.items():
        old.previous.old.dump(out/(name+".json"), book)
    old.previous.old.dump(out/"sha256.json", {p.name: digest(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "tokenizer", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    build(args.model, args.tokenizer, args.out)
