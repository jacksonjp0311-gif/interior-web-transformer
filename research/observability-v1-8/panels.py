"""Fresh single-token binding panels for v1.8.

Train, development, and panel A use disjoint familiar words. Panel B uses a disjoint
unseen word list. Names, values, templates, and context groups do not cross splits.
Tokenization is the pinned local GGUF vocabulary, with BOS off. No model forward runs here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preregistered import FILENAMES, MODEL_SHA256, N_CANDIDATES, N_GROUPS, N_TEMPLATES, POOL_SEED, SEEDS

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "evidence" / "binding_v1_7"
SEPARATOR = "<|endoftext|>"
SEP_ID = 248044
DELAYS = (2, 8, 32)

FAMILIAR = """
apple bread stone shell horse table ribbon cable planet wheel silver chair
forest copper brush anchor drum lemon pepper bridge coat cloud marble garden
beach river shirt spoon button pillow olive coral tiger bell book tower paper
chalk honey clock boot leaf melon mouse pearl sleeve blanket door peach bottle
needle glass grape fire trunk violin comet plate kettle train island barn flower
card carrot velvet shark crow ladder rabbit sweater window eagle scarf desk lamp
berry crown roof baker wing gold rose rice canoe finger plum yarn branch cave
balloon bear sail saddle flute hammer piano basket acorn goose corn lily nest
reed globe horn turtle mirror brick frog chest parrot glove wagon pebble palace
oak field lock coin cream cherry rope mint carpet vase notebook whale cotton
star pond hill fern wolf lake beacon camel sponge lace shoe chimney towel dove
bicycle creek mask wheat lizard hook prince orchid iris crystal arrow cactus
crab jacket walnut pouch bark lime shovel mango spear maze peanut canyon soap
potato syrup pencil beak fish cup boat castle fence chess whistle feather pine
bench teapot squash sketch seed strap squash
accordion album alloy altar anthem aquarium arcade aroma asphalt atlas attic
auction avocado bakery bamboo banner barcode barrel basil battalion beetle
blueprint booklet bracelet bracket brigade broccoli buckle buggy bulletin
bumper bunker bureau cabbage cafeteria campus capsule caravan cardboard
carnival cartoon cassette catapult cathedral cauliflower cement cemetery
ceramic charcoal cinnamon clinic clipboard cobra cockpit cocoa coconut comedy
compass compost concert concrete congressman console cougar coupon courtyard
cucumber cupboard curator curtain cushion dagger dairy dashboard dentist derby
diagram diamond diploma domino eclipse elephant elevator elk elm embroidery
emperor enamel encyclopedia envelope epoxy espresso faucet filament fireplace
flask football forecast forehead fortress foyer furnace gallon gasoline
glacier goggles gown gravity grocery gypsum harness harvest hinge iceberg
ivory jersey jewel kayak kindergarten laboratory labyrinth lattice laundry
lavender lawsuit leather library linen locksmith lookout luggage lumber
magazine magician mailbox mansion marathon mascara mattress memorial
microscope mitten mongoose monument mortar mosaic mosquito motorcycle mustard
nozzle
""".split()

UNSEEN = """
amber anvil apron badger barley basket beacon bison blender boulder bronze
bucket buffalo butter camel candle canyon cashew cedar celery cider cobalt
copper cosmos cradle cricket dolphin dragon drawer ember engine falcon fennel
flint fossil funnel galaxy garlic geyser goblet granite gravel guitar hammock
harbor heron iguana jaguar jasper kernel kettle kitten lantern lava leopard
lettuce lobster magnet mango mantle marble melon meteor millet mirror muffin
mural nutmeg olive onion orchid otter oyster paddle panda panther papaya
parsnip pebble pelican pepper pickle piston planet platter pocket poppy
possum prairie pumpkin python quartz rabbit radish raisin raven saddle salmon
sandal sapphire scarf seagull sesame shovel silver skillet sparrow spinach
sprout statue walnut
""".split()

NAMES = """
Emma Paul Mary James Alice David Peter Jane Sarah John Kate Anna Ben Lucy
Henry Grace Mark Rose Simon Ruby Luke Emily George Adam Julia Thomas Lily
Daniel Nina Lisa Sam Laura Eric Nancy Amy Alan Beth Frank Holly Steve Linda
Clara Iris Oliver Helen Glen Maria Diana Scott Tony Nora Kevin Joan Fred
Leon Oscar Walter Bruce Jean Susan Janet Chris Felix Roy Eva Blake Gary Sean
Sara Victor Carl Karen Owen Rachel Hugh Ian Dean Kyle Wade Neil Lois Ruth
Philip Aaron Abigail Adrian Agnes Albert Alfred Amos Andrea
Andrew Anita Anthony April Audrey Barry Betty Beverly Bonnie
Boyd Bradley Brenda Brent Brett Brian Brooke Bruce Calvin
Cameron Candace Carlton Carol Caroline Casey Cecil Celia
Charlene Charles Charlotte Cheryl Chester Chloe Chris Clara
Clarence Claude Clayton Clinton Clyde Colin Connie Constance
Cora Corey Curtis Cynthia Dale Dallas Damian Dana Darlene
Darren Dean Dean Denise Dennis Derek Diana Diane Dolores
Donna Doris Dorothy Dwight Earl Edith Edmund Edward Edwin
Eileen Elaine Eleanor Elena Elijah Ella Ellen Elsie Emily
Emma Eric Erica Ernest Estelle Ethel Eugene Eva Evan Evelyn
Faye Felix Fern Florence Floyd Frances Frank Fred Gail
""".split()

FAMILIES = {
    "train": [
        ("{name} packed the", "dawn", "birds"),
        ("The crate from {name} holds the", "dusk", "frogs"),
        ("{name} carried the", "noon", "boats"),
        ("The shelf tag for {name} shows the", "midnight", "owls"),
    ],
    "dev": [
        ("{name} selected the", "breakfast", "carts"),
        ("In the drawer, {name} placed the", "evening", "clouds"),
        ("{name} borrowed the", "sunrise", "trains"),
        ("The bin label for {name} shows the", "sunset", "lamps"),
    ],
    "A": [
        ("{name} ordered the", "recess", "bells"),
        ("On the receipt, {name} added the", "lunch", "drums"),
        ("{name} wrapped the", "tea", "flags"),
        ("The voucher for {name} lists the", "dinner", "kites"),
    ],
    "B": [
        ("{name} found the", "spring", "ducks"),
        ("During the count, {name} recorded the", "summer", "bees"),
        ("{name} donated the", "autumn", "crows"),
        ("The roster for {name} includes the", "winter", "geese"),
    ],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf-8")


class Tokenizer:
    def __init__(self, executable, model):
        self.executable = str(executable)
        self.model = str(model)
        self.cache = {}

    def fill(self, texts):
        todo = sorted(set(texts) - self.cache.keys())
        if not todo:
            return
        require(all(t and SEPARATOR not in t for t in todo), "Unexpected empty or reserved text")
        for begin in range(0, len(todo), 2048):
            group = todo[begin:begin + 2048]
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "prompts.txt"
                path.write_bytes(SEPARATOR.join(group).encode("utf-8"))
                run = subprocess.run(
                    [self.executable, "--model", self.model, "--file", str(path),
                     "--ids", "--no-bos", "--no-escape"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                )
            require(run.returncode == 0, "Local llama-tokenize failed: " + run.stderr.decode("utf-8", "replace")[:400])
            ids = json.loads(run.stdout)
            pieces = [[]]
            for token in ids:
                if token == SEP_ID:
                    pieces.append([])
                else:
                    pieces[-1].append(token)
            require(len(pieces) == len(group) and all(pieces), "Unexpected tokenizer split")
            self.cache.update(zip(group, pieces, strict=True))

    def __getitem__(self, text):
        return self.cache[text]


def prior_token_ids():
    """Token ids already used as cues or answers. Common prose words may still be single tokens."""
    spec = importlib.util.spec_from_file_location("panels17", PRIOR / "panels17.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    known = set(mod.historical_ids())
    for name in FILENAMES.values():
        book = json.loads((PRIOR / name).read_text(encoding="utf-8"))
        known.update(book["candidates"])
        for ctx in book["contexts"]:
            known.update(ctx["key_ids"])
            known.update(ctx["values"])
            for query in ctx["queries"]:
                known.update(query)
            for form in ctx["form"].values():
                for hist in form["histories"]:
                    known.update(hist)
            for chunk in ctx["unrelated"]:
                known.update(chunk)
            for chunk in ctx["competing"].values():
                known.update(chunk)
    return known


def eligible(tok, items, banned):
    tok.fill(" " + x for x in items)
    return [x for x in items if len(tok[" " + x]) == 1 and tok[" " + x][0] not in banned]


def assign_pools(tok):
    banned = prior_token_ids()
    template_words = set()
    for families in FAMILIES.values():
        for prefix, time, subject in families:
            template_words.update(prefix.format(name="x").lower().replace(",", "").split())
            template_words.add(time)
            template_words.add(subject)
    familiar = eligible(tok, list(dict.fromkeys(FAMILIAR)), banned)
    unseen = eligible(tok, list(dict.fromkeys(UNSEEN)), banned | set())
    names = eligible(tok, list(dict.fromkeys(NAMES)), banned)
    familiar = [w for w in familiar if w not in template_words]
    unseen = [w for w in unseen if w not in template_words and w not in familiar]
    names = [n for n in names if n not in familiar and n not in unseen]
    need_familiar = N_CANDIDATES * 3 + N_GROUPS * 3
    need_unseen = N_CANDIDATES + N_GROUPS
    require(len(familiar) >= need_familiar, f"Need {need_familiar} familiar words, have {len(familiar)}")
    require(len(unseen) >= need_unseen, f"Need {need_unseen} unseen words, have {len(unseen)}")
    require(len(names) >= N_GROUPS * 3 * 4, f"Need {N_GROUPS * 12} names, have {len(names)}")
    rng = random.Random(POOL_SEED)
    rng.shuffle(familiar)
    rng.shuffle(unseen)
    rng.shuffle(names)
    pools = {}
    for index, split in enumerate(("train", "dev", "A")):
        start = index * (N_CANDIDATES + N_GROUPS)
        block = familiar[start:start + N_CANDIDATES + N_GROUPS]
        pools[split] = (block[:N_CANDIDATES], block[N_CANDIDATES:], names[index * N_GROUPS * 3:(index + 1) * N_GROUPS * 3])
    block = unseen[:N_CANDIDATES + N_GROUPS]
    pools["B"] = (block[:N_CANDIDATES], block[N_CANDIDATES:], names[3 * N_GROUPS * 3:4 * N_GROUPS * 3])
    return pools


def validate(book):
    split = book["split"]
    candidates = book["candidates"]
    contexts = book["contexts"]
    require(split in SEEDS and book["seed"] == SEEDS[split], "Split seed mismatch")
    require(len(candidates) == len(set(candidates)) == N_CANDIDATES, "Candidate inventory")
    require(len(contexts) == N_GROUPS, "Context-group count")
    require(book["domain"] == ("unseen" if split == "B" else "familiar"), "Domain label")
    names, values, orders, quarters = set(), set(), [], []
    templates = []
    for ctx in contexts:
        v1, v2 = ctx["values"]
        keys = ctx["key_ids"]
        require(len(set(ctx["values"])) == 2 and len(set(keys)) == 2, "Two keys and two values")
        require(not values.intersection(ctx["values"]) and not names.intersection(keys), "Repeated identity")
        values.update(ctx["values"])
        names.update(keys)
        require(set(keys).isdisjoint(candidates) and set(ctx["values"]).issubset(candidates), "Key or value inventory")
        require(all(set(q).isdisjoint(candidates) for q in ctx["queries"]), "Query leaks a candidate")
        forms = ctx["form"]
        require(set(forms) == {"single", "single_donor", "A", "C"}, "Missing matched histories")
        def bound(form):
            return dict(zip(form["key_order"], form["answers"], strict=True))
        require(forms["single"]["answers"] == [v1] and forms["single_donor"]["answers"] == [v2], "Single-fact pair")
        require(bound(forms["A"]) == {0: v1, 1: v2} and bound(forms["C"]) == {0: v2, 1: v1}, "Crossed targets")
        require(Counter(sum(forms["A"]["histories"], [])) == Counter(sum(forms["C"]["histories"], [])),
                "Crossed histories must share a token multiset")
        require(len(forms["A"]["histories"][0]) == len(forms["C"]["histories"][0]), "Crossed length")
        require(len(forms["A"]["histories"][1]) == len(forms["C"]["histories"][1]), "Crossed length")
        require(forms["single"]["value_positions"] == [len(forms["single"]["histories"][0]) - 2], "Value before the period")
        pad = ctx["pad_id"]
        require(pad not in candidates and pad not in keys and pad not in ctx["values"], "Pad collides with an answer")
        require(len(ctx["position_prefix"]) == len(forms["single"]["histories"][0]), "Position-matched prefix length")
        require(all(t == pad for t in ctx["position_prefix"]), "Prefix must be the pad token")
        orders.append(tuple(forms["A"]["key_order"]))
        quarters.append(candidates.index(v1) // 8)
        templates.append(ctx["template"])
        for step in DELAYS:
            require(len(ctx["unrelated"][step - 1]) == len(ctx["competing"][str(step)]), "Delay length match")
    require(orders.count((0, 1)) == orders.count((1, 0)) == N_GROUPS // 2, "Fact order is unbalanced")
    require(sorted(Counter(quarters)) == [0, 1, 2, 3], "Answer positions do not cover every quartile")
    require(len(set(templates)) == N_TEMPLATES, "Template inventory")
    require(all(Counter(templates)[t] == N_GROUPS // N_TEMPLATES for t in set(templates)), "Template balance")


def _history(prefix, name, value):
    return f" {prefix.format(name=name)} {value}."


def make_split(split, pool, tok):
    words, distractors, names = pool
    families = FAMILIES[split]
    require(len(families) == N_TEMPLATES, "Template table")
    rng = random.Random(SEEDS[split])
    order = [0, 1] * (N_GROUPS // 2)
    rng.shuffle(order)
    quarters = [list(range(i * 8, i * 8 + 8)) for i in range(4)]
    for quarter in quarters:
        rng.shuffle(quarter)
    rotation = rng.sample(range(4), 4)
    tok.fill([" the"])
    pad = tok[" the"]
    require(len(pad) == 1, "Pad token must be one token")
    contexts = []
    for i in range(N_GROUPS):
        prefix, time, subject = families[i % N_TEMPLATES]
        key_names = names[3 * i:3 * i + 2]
        rival = names[3 * i + 2]
        slots = [quarters[(rotation[role] + i) % 4][i % 8] for role in range(2)]
        require(len(set(slots)) == 2, "Value slots collided")
        selected = [words[j] for j in slots]
        queries = [f" {prefix.format(name=k)}" for k in key_names]
        v1, v2 = selected
        key_order = [0, 1] if order[i] == 0 else [1, 0]
        single = [_history(prefix, key_names[0], v1)]
        donor = [_history(prefix, key_names[0], v2)]
        # C keeps the same statement order and exchanges only the two values.
        crossed_a = [_history(prefix, key_names[j], selected[j]) for j in key_order]
        crossed_c = [_history(prefix, key_names[j], selected[1 - j]) for j in key_order]
        require(Counter("".join(crossed_a)) == Counter("".join(crossed_c)), "Text multiset drifted")
        comp = _history(prefix, rival, distractors[i])
        short = [f" {subject.capitalize()} moved.", f" {subject.capitalize()} returned."]
        long = [f" The {subject} moved at {time}."]
        tok.fill([comp, *short, *long, *queries, *single, *donor, *crossed_a, *crossed_c, " the"])
        target_ids = {tok[" " + w][0] for w in words}
        def good(text):
            return not target_ids.intersection(tok[text])
        short = [s for s in short if good(s)]
        long = [s for s in long if good(s)]
        require(short and long and good(comp), f"Interference text collided in {split}/{i}")
        schedule = [rng.choice(long if step in DELAYS else short) for step in range(1, 33)]
        forms_text = {
            "single": single,
            "single_donor": donor,
            "A": crossed_a,
            "C": crossed_c,
        }
        contexts.append(dict(
            index=i, prefix=prefix, time=time, subject=subject, key_names=key_names, rival=rival,
            selected=selected, queries=queries, forms_text=forms_text, schedule=schedule, comp=comp,
            key_order=key_order,
        ))
    primary = []
    wholes = []
    for ctx in contexts:
        primary.extend(ctx["queries"])
        primary.extend(ctx["schedule"])
        primary.append(ctx["comp"])
        for text in ctx["forms_text"].values():
            primary.extend(text)
        for query in ctx["queries"]:
            for word in words:
                wholes.append(([" " + word], " " + word))
            parts = ctx["forms_text"]["single"] + [query]
            wholes.append((parts, "".join(parts)))
    tok.fill(primary)
    tok.fill([whole for _, whole in wholes])
    for parts, whole in wholes:
        require(sum((tok[p] for p in parts), []) == tok[whole], "Token boundaries do not survive concatenation")
    built = []
    for ctx in contexts:
        keys = [tok[" " + n][0] for n in ctx["key_names"]]
        query_ids = [tok[q] for q in ctx["queries"]]
        values = [tok[" " + w][0] for w in ctx["selected"]]
        forms = {}
        for tag, texts in ctx["forms_text"].items():
            hist = [tok[t] for t in texts]
            if tag in ("single", "single_donor"):
                answers = [values[0] if tag == "single" else values[1]]
                order = [0]
            elif tag == "A":
                answers = [values[j] for j in ctx["key_order"]]
                order = ctx["key_order"]
            else:
                answers = [values[1 - j] for j in ctx["key_order"]]
                order = ctx["key_order"]
            positions = []
            for h, answer in zip(hist, answers, strict=True):
                require(h.count(answer) == 1 and h[-2] == answer, "Value token is not the token before the period")
                positions.append(h.index(answer))
            forms[tag] = dict(answers=answers, histories=hist, history_text=texts, key_order=order, value_positions=positions)
        unrelated = [tok[t] for t in ctx["schedule"]]
        competing = {str(k): tok[ctx["comp"]] for k in DELAYS}
        for step in DELAYS:
            left, right = unrelated[step - 1], competing[str(step)]
            if len(left) < len(right):
                unrelated[step - 1] = left + [pad[0]] * (len(right) - len(left))
            elif len(right) < len(left):
                competing[str(step)] = right + [pad[0]] * (len(left) - len(right))
        built.append(dict(
            context_id=ctx["index"],
            replicate=split,
            template=ctx["index"] % N_TEMPLATES,
            key_names=ctx["key_names"],
            key_ids=keys,
            values=values,
            value_words=ctx["selected"],
            queries=query_ids,
            query_text=ctx["queries"],
            form=forms,
            pad_id=pad[0],
            position_prefix=[pad[0]] * len(forms["single"]["histories"][0]),
            unrelated=unrelated,
            competing=competing,
            family=dict(grammar=ctx["prefix"], neutral_time=ctx["time"], neutral_subject=ctx["subject"]),
        ))
    book = dict(
        version="1.8.0", split=split, seed=SEEDS[split],
        domain="unseen" if split == "B" else "familiar",
        candidates=[tok[" " + w][0] for w in words],
        candidate_words=words,
        contexts=built,
        token_checks=dict(bos=False, model_sha256=MODEL_SHA256),
    )
    validate(book)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.model.open("rb") as handle:
        model_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    require(model_hash == MODEL_SHA256, "Wrong local GGUF digest")
    tok = Tokenizer(args.tokenizer, args.model)
    pools = assign_pools(tok)
    books = {split: make_split(split, pools[split], tok) for split in SEEDS}
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, book in books.items():
        raw = encoded(book)
        name = FILENAMES[split]
        with (args.out / name).open("xb") as handle:
            handle.write(raw)
        hashes[name] = digest(raw)
    with (args.out / "panel_sha256.json").open("xb") as handle:
        handle.write(encoded(hashes))
    print(json.dumps(hashes))


if __name__ == "__main__":
    main()
