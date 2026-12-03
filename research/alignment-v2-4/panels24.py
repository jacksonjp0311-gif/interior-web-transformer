"""Generate prospective panels with the pinned native tokenizer, with no model inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from language24 import LANG

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "associative-v2"))
import panels20 as old
older = old.older

SIZES = {"train":64, "dev":32, "A":24, "B":24}
SEEDS = {"train":241071,"dev":242071,"A":243071,"B":244071}
VERBS = {"train":("selected","moved"),"dev":("brought","returned"),"A":("checked","lifted"),"B":("carried","delivered")}
EVENTS = ("sat near the harbor","stood beyond the gate","waited in the lobby","walked beside the lake")
COLORS = ("amber","green","blue","white","red","black","gray","pink")

# Supplemental authored pool. Only verified single-token words survive eligibility.
EXTRA="""blender toaster mixer napkin funnel whisk colander grater skillet teapot saucepan spoonful ladle mitt peeler spatula saucer trivet turnip radish shallot chive leek scallion lentil tamarind turmeric cumin paprika pistachio currant raisin fig plum quince nettle laurel thyme fennel dill clover sprig bud sapling cedar elm fir hemlock alder sycamore mulberry willow poplar spruce chestnut hawthorn daisy marigold peony tulip petal pansy thistle cattail dandelion parsley sage rosemary apricot kumquat papaya lychee tangerine nectarine melon squash marrow celery asparagus broccoli cauliflower cabbage carrot beet chard sorrel mussel clam salmon pike cod carp perch bass trout sardine anchovy tuna snapper eel mackerel scallop lobster shrimp oyster crayfish turtle lizard newt salamander gecko finch thrush gull wren heron peacock penguin grouse owl swan raven quail sparrow parrot falcon kite kestrel egret robin tern stork skunk lynx otter badger ferret sloth tapir rhino moose deer porcupine marmot rabbit lemur weasel stoat antelope gerbil donkey zebra bison polo rugby vault hockey golf medal bib crest brooch pin garter hem cuff frill stitch flannel tweed linen muslin satin silk spool bobbin buckle clasp latch lever hasp pliers wrench chisel mallet vise awl drill screw grommet pulley rivet cotter cleat flange plank slat dowel panel easel palette tripod sketch portrait mural pastel stencil gouache crayon octave treble tenor alto banjo mandolin cello oboe tuba cornet clarinet harp lute baton tuner cymbal chime horn drum fiddle guitar gong banister lintel beam column eave sill hearth mantle chimney shutter parapet portico shed gazebo lodge wharf pier hull mast rigging skiff punt kayak canoe sloop barge raft barometer beacon lantern lighter torch thermos cooler hamper caddy pouch sheath satchel basket harness sachet jug carafe decanter goblet decoy token pawn rook bishop knight king queen die counter checker domino die spool spool ring stud seal turf loam shale flint basalt pumice granite feldspar gypsum mica quartz copper tin lead nickel brass pewter silver iron steel shale beryl agate onyx topaz opal ruby amber coral pearl jade garnet crystal amethyst zircon fossil pebble gravel boulder geode orbit nebula crater eclipse planet comet meteor galaxy aurora tide swell foam spur cove isthmus basin delta ridge bluff fjord glade gulch marsh oasis grove thicket ledge knoll range mound hollow pillar chapel steeple atrium turret dome spire alcove cloister arcade loft storeroom ledger label invoice docket coupon ticket flyer stamp index journal audit essay booklet leaflet brochure placard sign emblem banner crest logo icon glyph numeral dash comma caret ampersand quote entry footnote gloss title stanza sonnet limerick fable myth legend lesson quiz rhyme phrase word alphabet number letter library recipe menu basket cargo parcel carton crate carton drum keg flask ampule vial tub canister canteen satchel pouch tray bin tote linen sachet fastener washer bracket brace spring coupling valve dial gauge hinge bearing clamp locket trinket keepsake charm cameo bauble relic chessboard cushion rug mat napkin doily bonnet helmet visor shawl vest cape scarf apron mitten moccasin sandal boot shoe slipper sock jacket smock tunic robe gown cloak veil shirt blouse hood shorts skirt kilt collar shawl mask smock computer server printer scanner monitor pointer joystick stylus handset tablet router modem terminal cable sensor motor pedal crank saddle spoke axle brake pedal gear cam pinion rotor piston gasket thrust strut wing rudder propeller engine nozzle throttle sled sledge ski toboggan wagon buggy chariot sleigh cart wheelbarrow cradle cot bunk couch hammock stool chair bench desk cabinet chest bureau cupboard cubby shelf cupboard frame rack dresser settee pouf quilt duvet bolster fleece wrap pillow towel curtain drape canopy awning tarp sail pennant lid cork stopper cap seal mesh net rope cord cable chain line filament fiber grit soot coal peat compost mulch seed husk cone bark thorn needle lichen moss""".split()

def read(path):
    return json.loads(path.read_bytes())

def build(model, tokenizer, dest):
    with model.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=older.MODEL_SHA256:
            raise ValueError("Incorrect tokenizer model")
    tok=older.Tokenizer(tokenizer,model)
    banned=older.prior_token_ids()
    old_names=set()
    for fname in older.FILENAMES.values():
        banned.update(read(older.HERE/"panels"/fname)["candidates"])
    for split in SIZES:
        for folder in ("causal-v1-9","associative-v2","interference-v2-1","expression-v2-2","reliable-v2-3"):
            for group in read(RESEARCH/folder/"panels"/(split+".json"))["groups"]:
                banned.update(group["candidates"])
                if folder in ("associative-v2","interference-v2-1","expression-v2-2","reliable-v2-3"):
                    old_names.update(group["keys"])
                    for chunk in group["competing"]:
                        banned.add(chunk[-1])
    fixed_text=[s for corpus in LANG.values() for s in corpus]
    fixed_text.extend(" "+s for s in COLORS+EVENTS)
    fixed_text.extend(" "+v+" the" for verbs in VERBS.values() for v in verbs)
    fixed_text.extend((" which item?\nAnswer: the","In the register, ",".\nName the item: the"," item as a gift."))
    tok.fill(fixed_text)
    for s in fixed_text:
        banned.update(tok[s])
    base=set(old.panels19.WORDS+old.EXTRA+EXTRA)
    # Additional item identities come from written English nouns and verified plural forms.
    nouns="contract receipt article letter plan map cookie sandwich book newspaper coin shell bone leaf fork photograph document file recipe report fossil disk feather reed tablet brush glove pad ring scroll bead drawing bottle bag chess puzzle card glass mug towel cushion watch spoon carpet stone blanket shovel bookcase chair ladder mirror string board fabric ornament salmon tile tile note draft envelope invitation stamp poster program outline voucher page collection coil jar rod trophy box brush sketch match dish torch pouch".split()
    nouns += """news paper contract argument project outline document rule form instruction index column table record plan goal task block vote question model source answer set point note sentence unit stamp drawer sample figure pattern account report result number file article worker request form photograph example field map schedule building town sheet film letter message station study base party state image light problem section idea band board book bill test cover mark box program budget cable data route ferry opportunity office wall path term ticket tag text title key team plane clock letter kind end month window bay card account message student photo room van train ship bus school hospital station field cloud gas plant register database picture stream document laptop photo machine key branch thing postcard script print label instrument tool textile newspaper book sign boat market trade park trail phone page coupon vehicle job pencil machine lane row topic bottle badge parcel petal letter record banner file proposal guide chapter tool speaker drum case plant film bulb wood fork menu scanner code sign book flute coin marble star ship wheel branch kit seal light disk building tower sample chair chart song file envelope car necklace alarm clock arrow wheel door lake hammer coaster weight turn jacket mat plane mask bench timer contract game puzzle microphone manual cable router poem phrase dictionary symbol signal restaurant suitcase pipe translation score set course picture card sample chair scale bucket museum camera bike program puzzle clock pump packet shoe keyboard cable model lamp bag blank address key test boat fruit house picture pen stem glass pattern note icon item label sketch blanket ticket orange photograph portrait bottle ingredient plate recipe card rug novel branch chair flag string mouse jacket pack log table guitar measure roll marker heart block bridge guide project picture coat field brush flower crystal camera mirror house invention education decision system material series equipment development policy collection ingredient competition observation decision union inspection sheet document pencil library report exhibit scroll turn lesson drawing station portrait machine""".split()
    plural={w+"s" for w in base|set(nouns) if not w.endswith(("s","x","ch","sh","y"))}
    plural.update(w+"es" for w in base if w.endswith(("x","ch","sh")))
    plural.update(w[:-1]+"ies" for w in base if w.endswith("y") and w[-2] not in "aeiou")
    words=older.eligible(tok,sorted(base|set(nouns)|plural),banned)
    random.Random(240003).shuffle(words)
    widths={s:max(32,2*n) for s,n in SIZES.items()}
    total=sum(widths.values())+8*len(SIZES)
    if len(words)<total:
        raise ValueError(f"Insufficient unused item tokens: {len(words)} for {total}")
    names=sorted((set(older.NAMES)|{w.capitalize() for w in nouns if w not in words[:total]}|{w.capitalize() for w in base|set(words[total:]) if w.lower() not in words[:total]})-old_names)
    tok.fill(names+["\n"+n for n in names]+["\n"])
    names=[n for n in names if len(tok[n])==1 and tok["\n"+n]==tok["\n"]+tok[n]]
    random.Random(240013).shuffle(names)
    if len(names)<64:
        raise ValueError(f"Insufficient fresh call signs: {len(names)}")
    books={}
    start=0
    for i,(split,n) in enumerate(SIZES.items()):
        rng=random.Random(SEEDS[split])
        width=widths[split]
        pool=words[start:start+width]
        other=words[start+width:start+width+8]
        start+=width+8
        tags=names[16*i:16*i+8]
        filler=names[16*i+8:16*i+16]
        verbs=VERBS[split]
        unrelated=["\n"+k+" "+event for k in filler for event in EVENTS]
        competing=["\n"+k+" "+verbs[1]+" the "+other[(j+a)%8] for j,k in enumerate(filler) for a in range(4)]
        tok.fill(unrelated+competing)
        book={"split":split,"seed":SEEDS[split],"language":[{"text":s,"ids":tok[s]} for s in LANG[split]],"groups":[]}
        pending=[]
        texts=set()
        for j in range(n):
            keys=rng.sample(tags,4)
            pair=pool[2*j:2*j+2]
            values=pair+rng.sample([w for w in pool if w not in pair],2)
            alphabet=values+rng.sample([w for w in pool if w not in values],28)
            rng.shuffle(alphabet)
            v=verbs[j%2]
            forms={str(a):["\n"+k+" "+v+" the "+values[h^a if h<2 else h] for h,k in enumerate(keys)] for a in (0,1)}
            questions=["\n"+k+" "+v+" which item?\nAnswer: the" for k in keys]
            more={}
            if split in ("A","B") and j<8:
                # All selectors remain fixed. Vary syntax alone and then also move positions.
                templates = [
                    ("{k} was responsible for the {item}", "{k} was responsible for which item?"),
                    ("{k} recorded one object, the {item}", "{k} recorded what?"),
                    ("{k} accepted delivery of the {item}", "{k} received which item?"),
                    ("{k} chose to keep the {item}", "{k} kept which item?"),
                    ("Yesterday {k} carried the {item}", "What did {k} carry?"),
                    ("During lunch {k} chose the {item}", "Which item did {k} choose?"),
                    ("{k} received the {item} as a gift.", "{k} received which gift?"),
                    ("In the register, {k} listed the {item} for sale.", "What did {k} list?"),
                ]
                statement, question = templates[j]
                more["position"]={"facts":{a:"\n"+statement.format(k=keys[0],item=values[int(a)]) for a in forms},
                                  "question":"\n"+question.format(k=keys[0])+"\nAnswer: the",
                                  "targets":[[" "+w] for w in pair]}
                colors=[COLORS[(2*j+h)%len(COLORS)] for h in (0,1)]
                more["two_token"]={"facts":{a:"\n"+keys[0]+" "+v+" the "+colors[int(a)]+" "+values[int(a)] for a in forms},
                                   "question":"\n"+keys[0]+" "+v+" which colored item?\nAnswer: the",
                                   "targets":[[" "+c," "+w] for c,w in zip(colors,pair)]}
            for spec in more.values():
                texts.update(spec["facts"].values())
                texts.add(spec["question"])
                for answer in spec["targets"]:
                    texts.update(answer)
                    texts.add(spec["question"]+"".join(answer))
            for row in forms.values():
                texts.update(row)
                texts.update(t+q for t in row for q in questions)
                texts.update(a+b for a,b in zip(row,row[1:]))
            texts.update(questions)
            texts.update(q+" "+w for q in questions for w in values)
            pending.append((keys,values,alphabet,forms,questions,rng.sample(range(4),4),
                            rng.sample(unrelated,32),rng.sample(competing,32),more))
        tok.fill(texts)
        for j,(keys,values,alphabet,forms,asks,order,dist,comp,more) in enumerate(pending):
            y=[tok[" "+w][0] for w in values]
            cand=[tok[" "+w][0] for w in alphabet]
            facts={a:[tok[t] for t in row] for a,row in forms.items()}
            for a,row in forms.items():
                for h,t in enumerate(row):
                    assert tok[t][1]==tok[keys[h]][0] and tok[t][-1]==y[h^int(a) if h<2 else h]
                    assert all(tok[t+q]==tok[t]+tok[q] for q in asks)
                assert all(tok[t+u]==tok[t]+tok[u] for t,u in zip(row,row[1:]))
            assert Counter(sum(facts["0"],[]))==Counter(sum(facts["1"],[]))
            for h,q in enumerate(asks):
                assert tok[q][1]==tok[keys[h]][0] and set(tok[q]).isdisjoint(cand)
                assert all(tok[q+" "+w]==tok[q]+tok[" "+w] for w in values)
            assert all(set(tok[t]).isdisjoint(cand) for t in dist+comp)
            g={"group":j,"family":verbs[j%2],"keys":keys,"words":values,"values":y,"candidates":cand,"order":order,
               "facts":facts,"questions":[tok[t] for t in asks],"unrelated":[tok[t] for t in dist],"competing":[tok[t] for t in comp]}
            if more:
                g["extension"]={}
                for arm,spec in more.items():
                    q=spec["question"]
                    targets=[]
                    for ans in spec["targets"]:
                        ids=sum((tok[t] for t in ans),[])
                        assert len(ids)==len(ans) and tok[q+"".join(ans)]==tok[q]+ids
                        targets.append(ids)
                    g["extension"][arm]={"facts":{a:tok[t] for a,t in spec["facts"].items()},"query":tok[q],"targets":targets}
            book["groups"].append(g)
        books[split]=book
    target_sets={s:set(t for g in b["groups"] for t in g["candidates"]) for s,b in books.items()}
    assert sum(map(len,target_sets.values()))==len(set.union(*target_sets.values()))
    dest.mkdir(exist_ok=False,parents=True)
    for s,b in books.items():
        old.dump(dest/(s+".json"),b)
    old.dump(dest/"sha256.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob("*.json"))})

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ("model","tokenizer","out"):
        ap.add_argument("--"+opt,type=Path,required=True)
    a=ap.parse_args()
    build(a.model,a.tokenizer,a.out)
