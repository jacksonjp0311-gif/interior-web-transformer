"""Post-fit enumeration of failures from the unchanged v2 training arithmetic audit.

Run with CPython without -O. This reads numerical receipts only. The optional CPU
arithmetic demonstration creates its own constant tensors without loading a model.
"""
import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
from statistics import median
from types import FunctionType


FROZEN_AUDIT_TEXT_SHA256 = "da3a3831ed4a46abbd3905cc536e126a9edc3bd62a6389b4b41643c7e6f476fc"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_audit(package):
    path = package / "audit_training20.py"
    source = path.read_text(encoding="utf8")
    if hashlib.sha256(source.encode("utf8")).hexdigest() != FROZEN_AUDIT_TEXT_SHA256:
        raise ValueError("The original audit source differs from the pinned LF-normalized text")
    tree = ast.parse(source)
    # Identify the one CE comparison, rather than relying on its current line number.
    ref = ast.dump(ast.parse("near(terms['ce'], sum(ce)/len(ce))", mode="eval").body)
    lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.dump(node) == ref]
    if len(lines) != 1:
        raise ValueError("Expected the pinned unique CE comparison")
    spec = importlib.util.spec_from_file_location("frozen_training_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, lines[0]


def summarize(rows):
    if not rows:
        return {"count": 0}
    delta = [r["logged_minus_recounted_nats"] for r in rows]
    return {"count": len(rows), "median_signed_nats": median(delta),
            "median_abs_nats": median(map(abs, delta)), "maximum_abs_nats": max(map(abs, delta)),
            "minimum_signed_nats": min(delta), "maximum_signed_nats": max(delta)}


def audit_training(package, archive):
    if not __debug__:
        raise RuntimeError("Run without -O so every original assertion executes")
    original, ce_line = load_audit(package)
    train_path = archive / "training.jsonl"
    panel = package / "panels" / "train.json"
    pins = json.loads((panel.parent / "sha256.json").read_bytes())
    if digest(panel) != pins[panel.name]:
        raise ValueError("Training panel digest differs")
    groups = json.loads(panel.read_bytes())["groups"]
    first_error = None
    try:
        original.audit(train_path, groups)
    except ValueError as exc:
        first_error = str(exc)
    observed = []
    ordinary = Counter()

    def observe(x, y):
        frame = inspect.currentframe().f_back
        if frame.f_code is not original.audit.__code__ or frame.f_lineno != ce_line:
            original.near(x, y)
            ordinary[frame.f_lineno] += 1
            return
        # Compare every CE with the exact original predicate. Keep failures visible
        # while allowing the original code to visit the remaining checks and rows.
        error = None
        try:
            original.near(x, y)
        except ValueError as exc:
            error = str(exc)
        row = frame.f_locals["row"]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Nonfinite CE prevents a numerical reconciliation")
        observed.append({"raw_line": len(observed)+1, "kind":row["kind"], "seed":row["seed"],
                         "step":row["step"], "tier":row["tier"], "train_log_softmax_ce_nats":x,
                         "mean_partition_minus_target_nats":y, "logged_minus_recounted_nats":x-y,
                         "original_applicable_tolerance_nats":max(2e-5, 1e-5*max(abs(x),abs(y))),
                         "original_failure":error})

    # The temporary function uses the frozen audit bytecode and a private globals
    # mapping. Other arithmetic checks still call original.near and raise on failure.
    visitor = FunctionType(original.audit.__code__, {**original.audit.__globals__, "near":observe},
                           original.audit.__name__, original.audit.__defaults__, original.audit.__closure__)
    coverage = visitor(train_path, groups)
    failed = [r for r in observed if r["original_failure"] is not None]
    if coverage["updates"] != len(observed) or (failed[0]["original_failure"] if failed else None) != first_error:
        raise ValueError("Enumerated CE failures disagree with the original fail-fast audit")
    coverage.pop("scope")
    labels = sorted({(r["kind"], r["seed"]) for r in observed})
    return {"schema":"v2.postscore.training-reconciliation.1",
            "training_sha256":digest(train_path),"train_panel_sha256":digest(panel),
            "frozen_audit_lf_text_sha256":FROZEN_AUDIT_TEXT_SHA256,
            "original_audit_status":"FAIL" if failed else "PASS", "first_original_error":first_error,
            "original_relative_tolerance":1e-5, "original_absolute_tolerance_nats":2e-5,
            "non_ce_checks":"All original non-CE arithmetic and structural checks completed at their unchanged predicates.",
            "non_ce_near_calls_completed":sum(ordinary.values()),
            "coverage":coverage,"all_updates":summarize(observed),"failed_updates":summarize(failed),
            "by_fit":[{"kind":k,"seed":s,
                       "all_updates":summarize([r for r in observed if (r["kind"],r["seed"])==(k,s)]),
                       "failed_updates":summarize([r for r in failed if (r["kind"],r["seed"])==(k,s)])} for k,s in labels],
            "original_ce_violations":failed,
            "limits":"Only the selected candidate logits and separately reduced log partition were saved per observation. Full historical logits cannot be replayed from these receipts. Teacher KL, retention, collateral and language terms enter the weighted-sum check as recorded scalars."}


def tensor_demo():
    import torch
    torch.set_num_threads(1)
    n = 131072
    targets = torch.tensor([0, 1, n//2, n-1])
    idx = torch.arange(len(targets))
    out = []
    for peak in (16.,18.):
        analytic = math.log1p((n-1)*math.exp(-peak))
        for dtype in (torch.float32, torch.float64):
            z = torch.zeros((4,n),dtype=dtype)
            z[idx,targets] = peak
            train = float(-z.log_softmax(-1)[idx,targets].mean())
            recount = sum(float(torch.logsumexp(v,0)) - float(v[k]) for v,k in zip(z,targets,strict=True))/len(z)
            out.append({"columns":n,"peak":peak,"dtype":str(dtype),"log_softmax_ce":train,
                        "partition_minus_target_ce":recount,"difference_nats":train-recount,
                        "analytic_ce":analytic})
    return {"scope":"Constructed CPU arithmetic only. No historical logits or model outputs used.",
            "torch_version":str(torch.__version__), "threads":torch.get_num_threads(),"rows":out}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tensor-demo",action="store_true")
    args=ap.parse_args()
    result=audit_training(args.package,args.archive)
    if args.tensor_demo:
        result["cpu_arithmetic_demonstration"]=tensor_demo()
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:result[k] for k in ("original_audit_status","all_updates","failed_updates","non_ce_near_calls_completed")}))


if __name__=="__main__":
    main()
