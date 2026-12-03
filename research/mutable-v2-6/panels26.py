"""Prepare v2.6 token books with the pinned offline tokenizer. No inference or fitting."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
V25 = HERE.parent / "ordered-v2-5"
TOKENIZER_SHA256 = "49ac76768cc968b55096c3a2e97e7d5a5f1078c76f8ab06e1f79461eb9543fbb"
SEEDS = {"A": 261041, "B": 262043, "extraA": 263047, "extraB": 264049}
PUNCT = dict(zip(SEEDS, "/+-=", strict=True))
FIELDS = (("owner", "field", "value"), ("user", "slot", "entry"))
PREFIX = {"store": ("we note", "we record"), "query": ("please show", "please give")}
ROLES = ("K", "R", "T", "J", "absent")
ANSWERS = ("A", "B", "C", "E", "U", "D", "X", "Y")

# Original fixed next-token probes. Split by paragraph, with the last token held out.
PROSE = """The tulips opened in the morning light
I caught the early bus to work
His niece drew a tiny blue house
The lamp cast shadows on the floor
Their dog waited beside the front door
A green umbrella stood in the corner
We watched a balloon drift above town
Her coat had two deep pockets
The gardener tied a ribbon around the stem
A small bird perched on the wire
They left clean sheets in the closet
He sprinkled cinnamon over the hot milk
She tucked a letter into her notebook
A new bridge connects the two islands
The apples fell onto the damp grass
Our train arrived just before lunch
The roof was covered in fallen leaves
The mountains turned pink at sunset
We walked along a path through the dunes
I put the kettle on the stove
Her youngest son learned to ride a bicycle
The cafe serves breakfast until noon
Our team won the match on Saturday
A row of ducks crossed the road
The curtains moved in the cool breeze
They stacked the chairs against the wall
The garden gate swung open slowly
A kitten peered out of the box
She smiled as the music started
The children shared a loaf of bread
He left his gloves on the train
They built a sand castle near the water

A narrow canal runs through the city
Her boots were covered in dry mud
The castle stands on a rocky hill
We heard an owl after dark
He wrote a reminder on his calendar
The baby dropped a spoon on the floor
She takes the dog out before breakfast
My favorite sweater has a red stripe
The painter stood back to admire the colors
His father taught him to play chess
A dog ran across the snowy field
They picked fresh lemons from the tree
She counted the coins in her hand
We rested beside a clear stream
An afternoon shower cooled the air
He made a small boat from paper
The pillow felt soft against her cheek
A bell rang in the distance
The last bus leaves at midnight
Our neighbors are moving next month
His desk faces a busy street
She made soup for the entire family
I heard rain falling on the roof
The book was open to the first page
They walked home along the riverside
We found a shortcut to the village
A blue scarf hung from the railing
The waiter placed a cup on the table
He closed the window before bed
She wore a silver ring on her finger
I folded the towels after lunch
The bike was parked outside the bakery"""
LANG = dict(zip(("A", "B"), (b.splitlines() for b in PROSE.split("\n\n")), strict=True))


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def inherited():
    if str(V25) not in sys.path:
        sys.path.append(str(V25))
    import panels25
    return panels25


def excluded():
    """Disallow previous identity tokens in all roles, including old distractors."""
    old = inherited()
    result = old.old_answer_ids()
    for name in old.SIZES:
        book = json.loads((V25 / "panels" / f"{name}.json").read_bytes())
        for rec in old.records(book):
            result.update(rec["ids"][j] for j in (rec["key"], rec["relation"], *rec["value"]))
    return result


def record(book, key, relation, value=(), variant=0):
    """Render current input and scoring positions. Only ids go to deployment."""
    if type(variant) is not int or not 0 <= variant < 8 or len(value) > 4:
        raise ValueError("Expected a registered layout and at most four observed tokens")
    markers, w = book["markers"], variant & 1
    km, rm, vm = markers["fields"][w]
    ids = list(markers["store" if value else "query"][w])
    parts = (("key", km, key), ("relation", rm, relation))
    coords = {}
    for role, label, token in (parts[::-1] if variant & 4 else parts):
        ids.extend((label, token))
        coords[role] = len(ids) - 1
    if value and not variant & 2:
        ids.append(markers["today"])
    ids.append(vm)
    start = len(ids)
    ids.extend(value)
    if value and variant & 2:
        ids.append(markers["today"])
    return dict(ids=ids, value=list(range(start, start + len(value))), **coords)


def construct(split, pool, tok):
    extra = split.startswith("extra")
    rng = random.Random(SEEDS[split])
    markers = dict(fields=[[tok[" " + label][0] for label in triple] for triple in FIELDS],
                   today=tok[" today"][0])
    for kind, phrases in PREFIX.items():
        markers[kind] = [tok[" " + p] if extra else [] for p in phrases]
    book = dict(split=split, seed=SEEDS[split], markers=markers, groups=[], competitors=[],
                language=[dict(text=t, ids=tok[t]) for t in LANG.get(split, ())])
    for j in range(0 if extra else 61):
        book["competitors"].append(dict(K=next(pool), R=next(pool), A=[next(pool)], variant=j % 8))
    for j in range(8 if extra else 12):
        length = 1 + j % 4
        group = {field: next(pool) for field in ROLES}
        # Rotate both by block and by length to avoid fixing any field to one position.
        variant = (0, 3, 5, 6, 7, 4, 2, 1, 1, 2, 4, 7)[j] ^ list(SEEDS).index(split)
        group.update(group=j, variant=variant, delay_order=[] if extra else rng.sample(range(61), 32))
        u, x = 1 + (j//4 + j)%4, 1 + (j+1)%4
        lengths = (length, length, 5-length, 5-length, u, u, x, x)
        for label, size in zip(ANSWERS, lengths, strict=True):
            group[label] = [next(pool) for _ in range(size)]
        if length > 1 and j//4 != 1:
            group["B"][0] = group["A"][0]
        if length > 2:
            group["A"][-2] = group["A"][0]
            group["B"][-2] = tok[" " + PUNCT[split]][0]
        book["groups"].append(group)
    return book


def render_checks(books, tok, reverse):
    """Verify tokenization of every layout, including joined continuations."""
    probes = {}
    for book in books:
        for group in book["groups"] + book["competitors"]:
            cases = [(group["K"], group["R"], group["A"])]
            if "J" in group:
                cases += [(group["K"], group["R"], group[k]) for k in ("B", "C", "E")]
                cases += [(group["J"], group["R"], group[k]) for k in ("U", "D")]
                cases += [(group["K"], group["T"], group[k]) for k in ("X", "Y")]
                cases += [(group["absent"], group["R"], ())]
                if book["split"].startswith("extra"):
                    cases += [(group["K"], group["R"], [group["J"]]),
                              (group["J"], group["T"], group["X"])]
            for k, r, v in cases:
                for layout in range(8):
                    write = record(book, k, r, v, layout)["ids"]
                    query = record(book, k, r, (), layout)["ids"]
                    for seq in (write, query, query + list(v)):
                        text = "".join(reverse[i] for i in seq)
                        probes[text] = seq
    tok.fill(probes)
    if any(tok[t] != seq for t, seq in probes.items()):
        raise ValueError("Marker, span or continuation failed the tokenizer round trip")


def build(model, tokenizer, dest):
    old = inherited()
    if digest(tokenizer) != TOKENIZER_SHA256 or digest(model) != old.previous.older.MODEL_SHA256:
        raise ValueError("Expected the pinned local tokenizer and GGUF")
    tok = old.previous.older.Tokenizer(tokenizer, model)
    base = set(old.previous.old.panels19.WORDS + old.previous.old.EXTRA + old.previous.EXTRA)
    forms = base | {w+"s" for w in base if not w.endswith(("s", "x", "ch", "sh", "y"))}
    candidates = forms | {w.capitalize() for w in base} | set(old.previous.older.NAMES)
    markers = old.MARKERS | {w for p in PREFIX.values() for phrase in p for w in phrase.split()}
    fixed = markers | set(PUNCT.values())
    tok.fill([" "+w for w in candidates | fixed] + [s for b in LANG.values() for s in b] +
             [" "+phrase for p in PREFIX.values() for phrase in p])
    if any(len(tok[" "+w]) != 1 for w in fixed):
        raise ValueError("Expected a single-token marker or punctuation symbol")
    banned = excluded() | {x for b in LANG.values() for s in b for x in tok[s]}
    if any(tok[" "+w][0] in banned for w in PUNCT.values()):
        raise ValueError("Punctuation identity reused")
    reverse = {tok[" "+w][0]: " "+w for w in sorted(fixed)}
    banned.update(reverse)
    ids = []
    for word in sorted(candidates):
        ts = tok[" "+word]
        if word.isalpha() and len(ts) == 1 and ts[0] not in banned:
            ids.append(ts[0])
            banned.add(ts[0])
            reverse[ts[0]] = " "+word
    random.Random(260013).shuffle(ids)
    pool = iter(ids)
    books = {name: construct(name, pool, tok) for name in SEEDS}
    render_checks(books.values(), tok, reverse)
    dest.mkdir(parents=True, exist_ok=False)
    for name, book in books.items():
        old.previous.old.dump(dest / f"{name}.json", book)
    old.previous.old.dump(dest / "sha256.json", {p.name: digest(p) for p in sorted(dest.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "tokenizer", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    a = parser.parse_args()
    build(a.model, a.tokenizer, a.out)
