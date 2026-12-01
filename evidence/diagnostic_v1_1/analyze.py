"""Offline, context-clustered analysis of frozen paired diagnostic scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import prepare
else:
    import prepare


HERE = Path(__file__).resolve().parent
STAGES = ("store", "d1", "d2", "pre", "post_write", "post_readonly")
READERS = ("template", "embed")
MODES = ("own", "swapped", "zero")
NATIVE = ("write_own", "write_swapped", "write_zero", "readonly_own", "readonly_swapped",
          "readonly_zero", "untouched", "intact", "oracle")
TRANSITIONS = (("store", "d1"), ("d1", "d2"), ("d2", "pre"), ("pre", "post_write"),
               ("pre", "post_readonly"), ("store", "d2"), ("store", "pre"),
               ("store", "post_write"))
SEED, DRAWS = 25011, 20_000
VOCAB = 248320


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bank_readers(domain):
    return (*READERS, "ridge") if domain == "familiar" else READERS


def unique_fields(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON field")
    return obj


def read_rows(path):
    data = path.read_bytes()
    return ([json.loads(line, object_pairs_hook=unique_fields) for line in data.splitlines()],
            hashlib.sha256(data).hexdigest())


def order(rows):
    require(all(isinstance(row, dict) and type(row.get("trial_id")) is int for row in rows),
            "Missing or invalid trial ID")
    table = {r["trial_id"]: r for r in rows}
    require(len(table) == len(rows), "Duplicate trial ID")
    return [table[i] for i in sorted(table)]


def check_prediction(pred, cues, candidates, full, label):
    fields = {"a", "b", "c", "v"} if full else {"a", "b", "c"}
    require(isinstance(pred, dict) and pred.keys() == fields, f"{label}: prediction fields")
    require(all(type(pred[k]) in (int, float) and math.isfinite(pred[k]) for k in ("a", "b")),
            f"{label}: nonfinite or nonnumeric twin score")
    require(type(pred["c"]) is int and pred["c"] in candidates, f"{label}: restricted winner")
    if full:
        v = pred["v"]
        require(type(v) is int and 0 <= v < VOCAB and (v not in candidates or v == pred["c"]),
                f"{label}: unrestricted winner")
    # Absolute scores for other candidates are absent. The recorded winner can still
    # be checked against both known cue scores and the stipulated lowest-ID tie rule.
    best_twin = min(zip(cues, (pred["a"], pred["b"])), key=lambda t: (-t[1], t[0]))[0]
    require(pred["c"] not in cues or pred["c"] == best_twin, f"{label}: winner versus twin scores")


def validate(manifest, references, predictions, allow_partial):
    inputs, saved = order(manifest), order(predictions)
    prepare.audit_design(inputs, references)
    table = {r["trial_id"]: r for r in saved}
    complete = len(table) == len(inputs)
    require(complete or allow_partial, "Partial panel requires --allow-partial")
    for i, row in table.items():
        require(0 <= i < len(inputs) and all(4*(i//4) + j in table for j in range(4)),
                "Only complete matched four-stream contexts are eligible")
        expected = inputs[i]
        require(expected.keys() <= row.keys() and json.dumps({k:row[k] for k in expected}, sort_keys=True)
                == json.dumps(expected, sort_keys=True), f"Trial {i}: input identity mismatch")
        bank, native = row.get("bank"), row.get("native")
        require(isinstance(bank, dict) and set(bank) == set(STAGES) and
                isinstance(native, dict) and set(native) == set(NATIVE), f"Trial {i}: stages or native arms")
        start = 0 if row["domain"] == "familiar" else prepare.DESIGN[row["replicate"]][1]
        candidates = range(start, start+32)
        cues = (inputs[i & ~1]["cue_id"], inputs[i | 1]["cue_id"])
        readers = bank_readers(row["domain"])
        for stage, snapshot in bank.items():
            require(isinstance(snapshot, dict) and set(snapshot) == {"D", *readers} and
                    type(snapshot["D"]) in (int, float) and math.isfinite(snapshot["D"])
                    and snapshot["D"] >= 0, f"Trial {i}: bank distance or stage fields at {stage}")
            for reader in readers:
                scores = snapshot[reader]
                require(isinstance(scores, dict) and set(scores) == set(MODES), f"Trial {i}: reader controls")
                for mode, pred in scores.items():
                    check_prediction(pred, cues, candidates, reader == "embed",
                                     f"Trial {i} {stage} {reader} {mode}")
        for arm, pred in native.items():
            check_prediction(pred, cues, candidates, True, f"Trial {i} native {arm}")
        require(bank["d2"] == bank["pre"] == bank["post_readonly"],
                f"Trial {i}: retained or read-only bank changed")
    for row in saved:
        i = row["trial_id"]
        twin = table[i ^ 1]
        for stage in STAGES:
            left, right = row["bank"][stage], twin["bank"][stage]
            require(left["D"] == right["D"], f"Trial {i}: twin bank distance")
            for reader in bank_readers(row["domain"]):
                require(left[reader]["swapped"] == right[reader]["own"] and
                        left[reader]["zero"] == right[reader]["zero"], f"Trial {i}: {reader} donor/zero")
        a, b = row["native"], twin["native"]
        for mode in ("write", "readonly"):
            require(a[mode+"_swapped"] == b[mode+"_own"] and a[mode+"_zero"] == b[mode+"_zero"],
                    f"Trial {i}: native {mode} donor/zero")
        require(a["untouched"] == b["untouched"], f"Trial {i}: reset control")
    return saved, complete


def context_metrics(pair, preds, full):
    a, b = preds
    first = a["a"] - a["b"]
    second = b["b"] - b["a"]
    require(math.isfinite(first) and math.isfinite(second), "Nonfinite within-lane margin")
    def credit(margin):
        return 1.0 if margin > 0 else (0.5 if margin == 0 else 0.0)
    metrics = {"M": first/2 + second/2, "balanced_2afc": (credit(first)+credit(second))/2}
    for field in (("c", "v") if full else ("c",)):
        metrics["exact_"+field] = sum(r["cue_id"] == p[field] for r, p in zip(pair, preds))/2
    return metrics


def extract_matrix(rows):
    # One row per context. Both domains and both twin lanes always share a bootstrap weight.
    records = []
    for start in range(0, len(rows), 4):
        group = rows[start:start+4]
        context = {}
        for offset, dom in enumerate(prepare.DOMAINS):
            pair = group[2*offset:2*offset+2]
            for stage in STAGES:
                context[dom,stage,"D"] = pair[0]["bank"][stage]["D"]
                for reader in bank_readers(dom):
                    for mode in MODES:
                        preds = [r["bank"][stage][reader][mode] for r in pair]
                        metrics = context_metrics(pair, preds, reader == "embed")
                        context.update({(dom,stage,reader,mode,k):v for k,v in metrics.items()})
            for arm in NATIVE:
                metrics = context_metrics(pair, [r["native"][arm] for r in pair], True)
                context.update({(dom,"native",arm,k):v for k,v in metrics.items()})
        records.append(context)
    return {k:np.array([r[k] for r in records], dtype=np.float64) for k in records[0]} if records else {}


def draw_weights(sizes, draws):
    rng = np.random.default_rng(SEED)
    strata = []
    for size in sizes:
        idx = rng.integers(size, size=(draws,size))
        counts = np.zeros((draws, size), dtype=np.float64)
        np.add.at(counts, (np.arange(draws)[:, None], idx), 1)
        strata.append(counts)
    return np.concatenate(strata, axis=1)


class Summary:
    """Collect statistics, then bootstrap many columns together with identical draws."""
    def __init__(self, weights):
        self.weights = weights
        self.pending = []

    def stat(self, values, *, distribution=False, hits=False):
        result = {"mean": float(values.mean())}
        if distribution:
            q = np.quantile(values, [0,.25,.5,.75,1]).tolist()
            result["quantiles"] = dict(zip(("min","q25","median","q75","max"), q))
            result["positive_zero_negative"] = [int((values > 0).sum()), int((values == 0).sum()),
                                                 int((values < 0).sum())]
        if hits:
            result.update(hits=int(2*values.sum()), streams=2*len(values))
        if self.weights is not None:
            self.pending.append((values, result))
        return result

    def finish(self):
        # Bound temporary memory independent of the number of readers and contrasts.
        for start in range(0, len(self.pending), 24):
            batch = self.pending[start:start+24]
            values = np.column_stack([v for v, _ in batch])
            # einsum here avoids a BLAS thread pool for a small context dimension.
            means = np.einsum("dc,cm->dm", self.weights, values, optimize=False) / len(values)
            endpoints = np.quantile(means, [.025,.975], axis=0)
            for j, (_, entry) in enumerate(batch):
                entry["ci95"] = endpoints[:,j].tolist()


def summarize(rows, sizes, draws, complete):
    n = len(rows)//4
    result = {"contexts": n, "streams": len(rows), "domains": {}, "domain_contrasts": {}}
    if not n:
        return result
    columns = extract_matrix(rows)
    stats = Summary(draw_weights(sizes,draws) if complete else None)
    def metrics(key, full=True):
        fields = ("M","balanced_2afc","exact_c","exact_v") if full else ("M","balanced_2afc","exact_c")
        return {f:stats.stat(columns[(*key,f)], distribution=f in ("M","balanced_2afc"),
                             hits=f.startswith("exact_")) for f in fields}
    def paired_effect(left, right, full=True):
        fields = ("M","balanced_2afc","exact_c","exact_v") if full else ("M","balanced_2afc","exact_c")
        return {f:stats.stat(columns[(*left,f)] - columns[(*right,f)]) for f in fields}
    for dom in prepare.DOMAINS:
        stages, native, changes = {}, {}, {}
        for stage in STAGES:
            stages[stage] = {"D": stats.stat(columns[dom,stage,"D"], distribution=True)}
            for reader in bank_readers(dom):
                stages[stage][reader] = {m:metrics((dom,stage,reader,m), reader == "embed") for m in MODES}
                for control in ("swapped","zero"):
                    stages[stage][reader]["own_minus_"+control] = paired_effect(
                        (dom,stage,reader,"own"), (dom,stage,reader,control), full=reader == "embed")
        for arm in NATIVE:
            native[arm] = metrics((dom,"native",arm))
        for reader in bank_readers(dom):
            changes[reader] = {}
            for earlier, later in (*TRANSITIONS, ("post_readonly","post_write")):
                key = earlier+"_minus_"+later
                changes[reader][key] = stats.stat(columns[dom,earlier,reader,"own","balanced_2afc"]
                                                  - columns[dom,later,reader,"own","balanced_2afc"])
        native_effects = {}
        for control in MODES:
            left, right = "readonly_"+control, "write_"+control
            native_effects[left+"_minus_"+right] = paired_effect((dom,"native",left),(dom,"native",right))
        comparisons = [(mode+"_own",mode+"_"+control)
                       for mode in ("write","readonly") for control in ("swapped","zero")]
        comparisons += [("intact","write_own"),("intact","untouched"),("oracle","intact")]
        native_controls = {left+"_minus_"+right:paired_effect((dom,"native",left),(dom,"native",right))
                           for left,right in comparisons}
        result["domains"][dom] = {"bank":stages, "native":native, "paired_2afc_differences":changes,
                                  "native_readonly_minus_standard":native_effects,
                                  "native_paired_controls":native_controls}
    for stage in STAGES:
        diffs = result["domain_contrasts"][stage] = {}
        for reader in READERS:
            diffs[reader] = stats.stat(columns["familiar",stage,reader,"own","balanced_2afc"]
                                       - columns["unseen",stage,reader,"own","balanced_2afc"])
    result["domain_contrasts"]["native"] = {
        arm:stats.stat(columns["familiar","native",arm,"balanced_2afc"]
                       - columns["unseen","native",arm,"balanced_2afc"]) for arm in NATIVE}
    stats.finish()
    return result


def strong(metrics):
    task, margin = metrics["balanced_2afc"], metrics["M"]
    checks = {"accuracy_at_least_0.65":task["mean"] >= .65,
              "accuracy_lower_above_chance":task["ci95"][0] > .5,
              "margin_lower_above_zero":margin["ci95"][0] > 0}
    return {"met": all(checks.values()), **checks}


def material(effect):
    return effect["mean"] >= .10 and effect["ci95"][0] > 0


def classify(rep):
    result = {"by_domain":{}, "familiar_minus_unseen":{}}
    for dom, part in rep["domains"].items():
        stages = {s:{r:strong(part["bank"][s][r]["own"]) for r in bank_readers(dom)} for s in STAGES}
        native = {arm:strong(measures) for arm,measures in part["native"].items()}
        declines = {}
        for early, late in TRANSITIONS:
            key = early+"_minus_"+late
            effect = part["paired_2afc_differences"]["template"][key]
            declines[key] = {"earlier_strong":stages[early]["template"]["met"],
                             "fall_at_least_0.10":effect["mean"] >= .10,
                             "lower_above_zero":effect["ci95"][0] > 0,
                             "met":stages[early]["template"]["met"] and material(effect)}
        protection = part["paired_2afc_differences"]["template"]["post_readonly_minus_post_write"]
        strong_all = all(stages[s]["template"]["met"] for s in STAGES)
        native_weak = not native["write_own"]["met"]
        native_upper_low = part["native"]["write_own"]["balanced_2afc"]["ci95"][1] < .65
        result["by_domain"][dom] = {
            "strong_bank": stages, "strong_native":native, "material_template_decline":declines,
            "query_interference": {"pre_to_write_decline":declines["pre_minus_post_write"]["met"],
                                   "readonly_protection":material(protection),
                                   "met": declines["pre_minus_post_write"]["met"] and material(protection)},
            "native_readout_failure": {"all_template_stages_strong":strong_all,
                                       "native_standard_below_strong":native_weak,
                                       "native_standard_upper_below_0.65":native_upper_low,
                                       "met":strong_all and native_weak and native_upper_low},
        }
    for stage, contrast in rep["domain_contrasts"].items():
        result["familiar_minus_unseen"][stage] = {reader:material(effect) for reader,effect in contrast.items()}
    return result


def replicated(assessments):
    a, b = assessments["A"], assessments["B"]
    final = {"by_domain":{}, "familiar_minus_unseen":{}}
    for dom in prepare.DOMAINS:
        x, y = (rep["by_domain"][dom] for rep in (a,b))
        final["by_domain"][dom] = {
            "strong_bank": {s:{r:x["strong_bank"][s][r]["met"] and y["strong_bank"][s][r]["met"]
                               for r in bank_readers(dom)} for s in STAGES},
            "strong_native": {arm:x["strong_native"][arm]["met"] and y["strong_native"][arm]["met"]
                              for arm in NATIVE},
            "material_template_decline": {k:v["met"] and y["material_template_decline"][k]["met"]
                                         for k,v in x["material_template_decline"].items()},
            "query_interference": x["query_interference"]["met"] and y["query_interference"]["met"],
            "native_readout_failure":x["native_readout_failure"]["met"] and y["native_readout_failure"]["met"],
        }
    for stage, tests in a["familiar_minus_unseen"].items():
        final["familiar_minus_unseen"][stage] = {r:ok and b["familiar_minus_unseen"][stage][r]
                                                for r,ok in tests.items()}
    return final


def analyze(manifest, references, predictions, *, allow_partial=False, draws=DRAWS):
    saved, complete = validate(manifest, references, predictions, allow_partial)
    groups = {k:[r for r in saved if r["replicate"] == k] for k in prepare.DESIGN}
    by_rep = {k:summarize(g, [len(g)//4], draws, complete) for k,g in groups.items()}
    pooled = summarize(saved, [len(g)//4 for g in groups.values()], draws, complete)
    result = {"status":"complete" if complete else "partial_descriptive_only",
              "by_replicate":by_rep, "pooled_exploratory":pooled,
              "interpretation":[
                  "M is half the lane-0 minus lane-1 difference in the same two cue scores; "
                  "native M uses unnormalized vocabulary logits. Each 2AFC tie receives half credit.",
                  "D is the Frobenius distance between the two history banks. Reversing their order "
                  "preserves D. Two literal zero banks have D=0. Native logits have no bank distance.",
                  "Template scores use labeled references for both domains. Embedding scores and the "
                  "original familiar-only ridge readout are secondary. Failure to meet a threshold "
                  "leaves the mechanism weak or inconclusive.",
                  "Pooled summaries retain replicate sizes and cannot replace replicate-specific tests.",
              ]}
    if complete:
        tests = {k:classify(v) for k,v in by_rep.items()}
        result["qualification"] = {"per_replicate":tests, "both_replicates":replicated(tests)}
        result["bootstrap"] = {"resamples":draws,"seed":SEED,"method":"percentile",
                               "unit":"matched four-stream context","pooled_strata":["A","B"]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=HERE/"inputs.jsonl")
    p.add_argument("--references",type=Path,default=HERE/"references.jsonl")
    p.add_argument("--predictions",type=Path,default=HERE/"predictions.jsonl")
    p.add_argument("--allow-partial",action="store_true")
    args=p.parse_args()
    try:
        inputs, ih = read_rows(args.inputs)
        refs, rh = read_rows(args.references)
        scores, ph = read_rows(args.predictions)
        result = analyze(inputs,refs,scores,allow_partial=args.allow_partial)
        result.update(inputs_sha256=ih,references_sha256=rh,predictions_sha256=ph)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError,OSError) as exc:
        p.exit(1,f"{exc}\n")


if __name__ == "__main__":
    main()
