"""Verify public first-query route distributions, geometry and intervention receipts without model code."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


ARMS=("own","swapped","zero")
MODES=("ordinary","shared","uniform","oracle","no_write","identity","patch")
SCALES=("raw","matched")
WIDTH=2048
SLOTS=64
TOP_K=4


def check(ok,text):
    if not ok: raise ValueError(text)


def close(a,b,atol=1e-11,rtol=1e-8,label="scalar comparison"):
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*max(abs(a),abs(b)),
          f"{label}: {a!r} differs from {b!r}")


def softmax(values):
    z=[math.exp(x-max(values)) for x in values]
    return [v/math.fsum(z) for v in z]


def l2(v):
    return math.sqrt(math.fsum(x*x for x in v))


def vecdiff(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def peak(a):
    return max(map(abs,a),default=0.)


def js(a,b):
    def term(x,m): return x*math.log(x/m) if x>0 else 0.
    return .5*math.fsum(term(x,(x+y)/2)+term(y,(x+y)/2) for x,y in zip(a,b,strict=True))


class Report:
    def __init__(self):
        self.count=Counter()
        self.maximum=defaultdict(float)
        self.minimum={}

    def value(self,k,v):
        check(math.isfinite(v),"Nonfinite output "+k)
        self.maximum[k]=max(self.maximum.get(k,-math.inf),v)
        self.minimum[k]=min(self.minimum.get(k,math.inf),v)

    def result(self):
        return dict(counts=dict(self.count),extrema={k:dict(min=self.minimum[k],max=self.maximum[k])
                                                    for k in sorted(self.minimum)})


def route(a,temp,rep):
    raw,scaled=a["write_logits"],a["write_logits_scaled"]
    ids,weights=a["selected_slots"],a["selected_weights"]
    read,alpha=a["read_logits_scaled"],a["alpha"]
    check(all(len(x)==SLOTS for x in (raw,scaled,read,alpha)) and len(ids)==len(weights)==TOP_K
          and len(set(ids))==TOP_K and all(type(i) is int and 0<=i<SLOTS for i in ids),"Invalid routing shape or slots")
    check(all(math.isfinite(x) for arr in (raw,scaled,read,alpha,weights) for x in arr),"Nonfinite route")
    for x,s in zip(raw,scaled,strict=True):
        close(x/temp,s,2e-7,1e-7,"write temperature")
    # Check top-k values in order; equal boundary values admit any selected tied slot.
    check([scaled[i] for i in ids]==sorted(scaled,reverse=True)[:TOP_K],"Wrong top-k slots")
    for actual,expected,kind in ((weights,softmax([scaled[i] for i in ids]),"selected_write"),
                                 (alpha,softmax(read),"dense_read")):
        err=peak(vecdiff(actual,expected))
        check(err<=2e-7 and abs(math.fsum(actual)-1)<5e-7 and min(actual)>=0,"Invalid "+kind)
        rep.value(kind+"_softmax_abs_error",err)
    rep.count["arm_routes"]+=1


def check_components(r,projected,rep):
    p="projected_" if projected else ""
    c,routing=r[p+"content_norm"],r[p+"routing_norm"]
    total=r["delta_projected_norm" if projected else "delta_mix_norm"]
    dot=r["projected_cross_dot" if projected else "mix_cross_dot"]
    ec=r["projected_max_abs_error" if projected else "mix_max_abs_error"]
    check(min(c,routing,total,ec)>=0,"Negative geometric norm")
    # Convert registered coordinate closure precision to a conservative Euclidean bound.
    actual_bound=(2e-5 if projected else 2e-6)+2e-5*(c+routing)
    check(ec<=actual_bound,"Vector closure outside registered tolerance")
    vector_error=math.sqrt(WIDTH)*ec
    close(total*total,c*c+routing*routing+2*dot,
          (2*total+vector_error)*vector_error+2e-12,2e-9,"squared-norm closure")
    close(r[p+"content_total_dot"],c*c+dot,c*vector_error+2e-12,2e-9,"content·total")
    close(r[p+"routing_total_dot"],routing*routing+dot,routing*vector_error+2e-12,2e-9,"routing·total")
    check(abs(dot)<=c*routing+2e-12+2e-9*c*routing,"Cross dot violates Cauchy inequality")
    lc=r["linear_"+p+"content_margin"]
    lr=r["linear_"+p+"routing_margin"]
    close(lc+lr,r["linear_"+p+"mix_margin"],1e-12,1e-12,"Additive signed linear contrast")
    rep.value(p+"coordinate_closure_abs_error",ec)
    rep.value(p+"squared_norm_identity_abs_error",abs(total*total-(c*c+routing*routing+2*dot)))
    rep.count["vector_geometry_closures"]+=1


def contrast(row,k,rep):
    cmp="swapped" if k=="donor" else "zero"
    a,b=row["routing"]["own"],row["routing"][cmp]
    geo=row["geometry"][k]
    errors=row["checks"]["contrasts"][k]
    check(all(math.isfinite(v) for v in (*geo.values(),*errors.values())),"Nonfinite geometry receipt")
    da=vecdiff(a["alpha"],b["alpha"])
    da_norm=l2(da)
    dl_norm=l2(vecdiff(a["read_logits_scaled"],b["read_logits_scaled"]))
    close(da_norm,geo["alpha_delta_norm"],1e-12,1e-12,"attention-difference norm")
    close(dl_norm,geo["read_logits_delta_norm"],1e-12,1e-12,"read-logit difference norm")
    close(js(a["alpha"],b["alpha"]),geo["alpha_js_nats"],1e-15,1e-8,"attention JS nats")
    sa,sb=set(a["selected_slots"]),set(b["selected_slots"])
    close(len(sa&sb)/len(sa|sb),geo["write_mask_jaccard"],1e-7)
    check_components(geo,False,rep)
    check_components(geo,True,rep)
    for label in ("prefix_max_abs","projection_cast_delta_max_abs","residual_delta_reconstruction_max_abs",
                  "query_write_recurrence_max_abs"):
        x=errors[label]
        check(x>=0,"Negative maximum absolute error")
        rep.value(k+"_"+label,x)
    bound=2e-5+2e-5*(geo["projected_content_norm"]+geo["projected_routing_norm"])
    check(geo["residual_max_abs_error"]<=bound,"Residual decomposition exceeds registered tolerance")
    rep.value(k+"_residual_coordinate_closure_abs_error",geo["residual_max_abs_error"])
    # Receipts separate prefix differences, projection cast and residual-add rounding.
    # The entire error of a measured delta is at most sqrt(d) times its largest component.
    close(geo["base_residual_delta_norm"],0,math.sqrt(WIDTH)*errors["prefix_max_abs"]+1e-14,0,"Prefix norm")
    close(geo["injection_delta_norm"],geo["delta_projected_norm"],
          math.sqrt(WIDTH)*errors["projection_cast_delta_max_abs"]+1e-12,1e-10,"Projected/injected delta")
    close(geo["residual_delta_norm"],geo["injection_delta_norm"],
          geo["base_residual_delta_norm"]+math.sqrt(WIDTH)*errors["residual_delta_reconstruction_max_abs"]+1e-12,
          1e-10,"Residual/injected delta")
    check(errors["query_write_recurrence_max_abs"]<=2e-6,"Query write recurrence error")
    if errors["prefix_max_abs"]==0 and a["write_logits"]==b["write_logits"]:
        # Norms computed on separately rounded FP32 writes. Each deposit row has norm <=1.
        scale=geo["pre_delta_norm"]
        rep.value(k+"_common_deposit_bank_norm_rescaling_abs_error",abs(geo["post_delta_norm"]-.9*scale))
        close(geo["post_delta_norm"],.9*scale,4e-6,2e-6,"Equal-write bank contrast")
        rep.count["identical_prefix_and_write_contrasts"]+=1
    if k=="donor":
        for stage,key in (("alpha","alpha_delta_norm"),("read_logits","read_logits_delta_norm"),
                         ("mix","delta_mix_norm"),("projected","delta_projected_norm"),
                         ("injected","injection_delta_norm"),("residual","residual_delta_norm")):
            # Stage D subtracts in the observation dtype (float32), geometry subtracts in float64.
            close(row["stages"][stage]["D"],geo[key],1e-12,2**-23,"Independent stage distance "+stage)
        weight=lambda x:[dict(zip(x["selected_slots"],x["selected_weights"],strict=True)).get(i,0.) for i in range(SLOTS)]
        for s,d in (("write_logits",l2(vecdiff(a["write_logits"],b["write_logits"]))),
                    ("mask",math.sqrt(len(sa^sb))),("write_weights",l2(vecdiff(weight(a),weight(b))))):
            close(d,row["stages"][s]["D"],1e-12,2**-23,s+" distance")
    rep.count["contrasts"]+=1


def control_matrix(row,twin,anchor,rep):
    iv=row["intervention_stages"]
    check(set(iv)==set(row["native"])=={m+"_"+s for m in MODES for s in SCALES},"Missing intervention")
    for mode in MODES:
        raw,matched=(iv[mode+"_"+s] for s in SCALES)
        for arm in ARMS:
            n=raw["control_norms"][arm]
            v=matched["control_norms"][arm]
            check(n>=0 and v>=0,"Negative injection norm")
            close(v,anchor if n>0 else 0.,1e-12,4e-6,"Matched common norm "+mode+" "+arm)
            if n==0:
                rep.count["zero_directions"]+=1
                rep.count["zero_direction_"+mode+"_"+arm]+=1
            else: rep.value("matched_relative_norm_error",abs(v/anchor-1))
            rep.count["matched_norms"]+=1
        for s in SCALES:
            tag=mode+"_"+s
            rec=iv[tag]
            close(rec["norm"],rec["control_norms"]["own"])
            if mode!="oracle":
                for which in ("native","intervention_stages"):
                    x,y=row[which][tag],twin[which][tag]
                    check(x["swapped"]==y["own"] and x["zero"]==y["zero"],"Nonreciprocal "+tag)
                check(rec["control_norms"]["swapped"]==twin["intervention_stages"][tag]["control_norms"]["own"],
                      "Nonreciprocal norm "+tag)
        if mode in ("patch","no_write"):
            check(raw["control_norms"]["zero"]==0.,"Zero-source bypass/patch has nonzero direction")
    for arm in ARMS:
        close(iv["identity_raw"]["control_norms"][arm],row["stages"]["mix"]["control_norms"][arm],
              1e-12,1e-8,"Identity mixture")
        close(iv["ordinary_raw"]["control_norms"][arm],row["stages"]["injected"]["control_norms"][arm],
              1e-12,1e-8,"Ordinary measured injection")
    check(iv["ordinary_raw"]==row["stages"]["injected"],"Ordinary intervention differs from actual injection")


def read_json(file): return json.loads(file.read_bytes())


def verify(directory):
    p=Path(directory)
    manifest=read_json(p/"archive_sha256.json")
    expected={"calibration.json","execution.json","panels.json","positive_predictions.jsonl",
              "resource.json","summary.json","timings.jsonl","writer_predictions.jsonl"}
    check(set(manifest)==expected,"Incomplete archive hash manifest")
    for name,digest in manifest.items():
        check(name==Path(name).name and hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,"Archive hash "+name)
    panel=read_json(p/"panels.json")
    cal=read_json(p/"calibration.json")
    exe=read_json(p/"execution.json")
    before=exe["before"]
    check(exe["suites"]=={"keyed":"complete","positive":"complete"} and before==exe["after"] and
          before["inference_mode"] and not any(before[k] for k in
          ("grad_enabled","trainable_parameter_tensors","training_modules","parameter_tensors_with_grad"))
          and exe["versioned_parameter_tensors"]==exe["unchanged_parameter_versions"],"Frozen-state receipt")
    check(cal["panel_sha256"]==manifest["panels.json"] and exe["panel_sha256"]==manifest["panels.json"],
          "Input/receipt mismatch")
    slots={(r["replicate"],r["domain"]):r["slots"] for r in cal["oracle"]}
    check(len(slots)==4 and len(cal["readers"])==52 and cal["reference_streams"]==384,"Calibration coverage")
    temp=cal["routing_units"]["temperature"]
    check(temp==5. and cal["anchor"]["alpha"]==cal["zero_routing"]["alpha"] and cal["anchor"]["norm"]>0,
          "Common zero-bank norm and read route")
    report=Report()
    schedule={r["trial_id"]:r for r in panel["keyed"]}
    rows=[json.loads(line) for line in (p/"writer_predictions.jsonl").read_bytes().splitlines()]
    by={r["trial_id"]:r for r in rows}
    check(len(by)==len(rows)==128 and set(by)==set(schedule),"Unique keyed rows")
    for row in rows:
        trial=row["trial_id"]
        check(all(row[k]==v for k,v in schedule[trial].items()),"Trial differs from manifest")
        twin=by[row["donor_trial_id"]]
        check(twin["donor_trial_id"]==trial and row["context_id"]==twin["context_id"],"Bad twin")
        start=0 if row["domain"]=="familiar" else (65536 if row["replicate"]=="A" else 65568)
        check(row["oracle_slot"]==slots[row["replicate"],row["domain"]][row["cue_id"]-start],"Recipient oracle lookup")
        check(row["routing"]["swapped"]==twin["routing"]["own"] and row["routing"]["zero"]==cal["zero_routing"],
              "Wrong routed control")
        for arm in ARMS: route(row["routing"][arm],temp,report)
        for k in ("donor","zero"): contrast(row,k,report)
        control_matrix(row,twin,cal["anchor"]["norm"],report)
        z,f,u=(row["delays"][k] for k in ("d0","frozen2","update2"))
        check(row["checks"]["frozen_bank_equal"] is True and f["bank"]==z["bank"]==row["stages"]["pre"]
              and z["native"]==row["native"]["ordinary_raw"] and f["intact"]==u["intact"] and z["intact"]==row["intact"],
              "Delay controls")
        replay=row["checks"]["frozen_replay_logits_max_abs"]
        report.value("frozen_replay_logits_max_abs",replay)
        check(replay<=1e-3 and replay>=0,"Frozen replay logit error")
        for arm in ARMS:
            a,b=f["native"][arm],z["native"][arm]
            bound={"own":replay,"swapped":twin["checks"]["frozen_replay_logits_max_abs"],"zero":0.}[arm]
            check(peak(vecdiff(a["scores"],b["scores"]))<=bound+1e-6,"Frozen replay candidate delta")
            if bound==0: check(a==b,"Identical forward has different output")
        if f["native"]==z["native"]: report.count["frozen_identical_record"]+=1
        steps=row["checks"]["updating_step_norms"]
        check(len(steps)==2 and all(v>=0 and math.isfinite(v) for v in steps),"Delay step lengths")
        for v in steps: report.value("updating_step_norm",v)
        report.count["lanes"]+=1
    replay_events=[json.loads(x) for x in (p/"timings.jsonl").read_bytes().splitlines()]
    direct=[x for x in replay_events if x.get("stage")=="direct_swap_check"]
    check(len(direct)==2 and {x["replicate"] for x in direct}=={"A","B"},"Direct replay coverage")
    for event in direct:
        e=event["max_abs"]
        check(e>=0 and math.isfinite(e) and event["within_1e_3"]==(e<=1e-3),"Inconsistent swap replay receipt")
        report.value("direct_swap_different_batch_max_abs",e)
        report.count["direct_swap_within_tolerance"]+=int(e<=1e-3)
    report.count["archive_digests"]=len(manifest)
    out=report.result()
    out["scope"]="Independent checks of stored routing arrays and signed scalar geometry. Full bank, residual and component vectors are not archived."
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().folder),indent=2,allow_nan=False))
