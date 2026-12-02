"""Recount v2.1 equations and checkpoint parity on synthetic features, without Qwen."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch

import memory21

HERE = Path(__file__).resolve().parent
VERSION = "3.12.10"
TORCH = "2.15.0+cpu"
SEED = 211937
PINS = {
    "201": "a60e7c89a9670749a988a89dd843d38a8515f8028955ba0472d30ead62019050",
    "202": "c8295ece9631dc66a1d0b4089ec8d43312541cce75d28abe118d0864da079cc2",
}
LIMITS = {"parity": 0.0, "overlap_read": 2e-4, "attenuation_state": 2e-4,
          "ridge_state": .001, "ridge_inverse": .001, "inverse_symmetry": 0.0}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maximum(a, b):
    return float((a.double() - b.double()).abs().max())


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


@torch.no_grad()
def parity(source, seed):
    g = generator(SEED + seed)
    probe = lambda: torch.randn(2, source.width, generator=g)
    model = memory21.Memory.from_v20(source, "additive64", "original")
    corrected = memory21.Memory.from_v20(source, "additive64", "corrected")
    states = [m.initial(2) for m in (source, model, corrected)]
    key_anchor, value_anchor, query_residual = probe(), probe(), probe()
    widths = source.width
    matrix_reference = torch.zeros_like(states[0], dtype=torch.float64)
    deposit_coefficients = []
    keys = []
    values = []
    cap_events = 0
    max_state = max_query = max_corrected = max_coefficient = max_overlap = 0.
    min_cap = 1.
    for t in range(36):
        # Late writes must induce the original global scale. Inputs deliberately overlap.
        key = key_anchor + (.2 if t % 3 else .9) * probe()
        value = value_anchor + .13 * probe()
        context = probe()
        source_state = source.write(states[0], key, value, context)
        next_state, event = model.write_traced(states[1], key, value, context)
        corrected_state = corrected.write(states[2], key, value, context)
        states = [source_state, next_state, corrected_state]
        max_state = max(max_state, maximum(source_state, next_state), maximum(source_state, corrected_state))
        q = key_anchor + .5 * probe()
        z = source.query(source_state, q, query_residual)
        max_query = max(max_query, maximum(z, model.query(next_state, q, query_residual)))
        max_corrected = max(max_corrected, maximum(z, corrected.query(corrected_state, q, query_residual)))
        # Reconstruct every coefficient and the read independently in fp64, using actual fp32 addresses.
        alpha = event["alpha"].double()
        cap_events += int((alpha < 1).sum())
        min_cap = min(min_cap, float(alpha.min()))
        lex = memory21.memory20.unit(value) * source.value_norm
        transform_arg = torch.cat((lex, memory21.memory20.unit(key)*source.value_norm), dim=1)
        v = (memory21.memory20.unit(lex + source.wv(transform_arg))*source.value_norm).double()
        k = event["key"].double()
        deposit_coefficients = [old*alpha for old in deposit_coefficients] + [event["beta"].double()*alpha]
        keys.append(k)
        values.append(v)
        # Rebuild from individual past deposits at the endpoint; check queried superposition at every write.
        u = source.address(q, read=True).double()
        overlaps = (torch.stack(keys)*u).sum(-1)
        weighted = torch.stack(deposit_coefficients)*overlaps
        explicit_read = (torch.stack(values)*weighted.unsqueeze(-1)).sum(0)
        max_overlap = max(max_overlap, maximum(explicit_read, (source_state.double() @ u.unsqueeze(-1)).squeeze(-1)))
    for k, v, c in zip(keys, values, deposit_coefficients, strict=True):
        matrix_reference += (c[:,None]*v).unsqueeze(2)*k.unsqueeze(1)
    max_coefficient = maximum(matrix_reference, source_state)
    zero = model.query(model.initial(2), key_anchor, query_residual)
    zero_err = max(maximum(zero, query_residual),
                   maximum(corrected.query(corrected.initial(2), key_anchor, query_residual), query_residual))
    result = dict(seed=seed,lanes=2,writes_per_lane=36,value_width=widths,address_width=64,
                  state_max_abs=max_state, original_query_max_abs=max_query,
                  zero_initialized_correction_query_max_abs=max_corrected,zero_bank_residual_max_abs=zero_err,
                  cap_events=cap_events,minimum_global_alpha=min_cap,
                  coefficient_state_max_abs=max_coefficient,overlap_read_max_abs=max_overlap)
    if (max(max_state,max_query,max_corrected,zero_err)>LIMITS["parity"] or cap_events==0
            or max_coefficient>LIMITS["attenuation_state"] or max_overlap>LIMITS["overlap_read"]):
        raise ValueError(("Checkpoint parity or additive decomposition failed", result))
    return result


@torch.no_grad()
def ridge_case(name, steps, width, seed):
    gen = generator(seed)
    kdim = 62
    if name == "long_near_collinear":
        axis = torch.randn(1, kdim, generator=gen)
        keys = axis + 1e-5*torch.randn(steps, kdim,generator=gen)
    else:
        keys = torch.randn(steps,kdim,generator=gen)
    keys = torch.nn.functional.normalize(keys,dim=1)
    values = torch.nn.functional.normalize(torch.randn(steps,width,generator=gen),dim=1)*width**.5
    beta = torch.rand(steps,generator=gen)
    beta[::17]=0
    eye = torch.eye(kdim, dtype=torch.float64)
    gram = memory21.RIDGE*eye
    cross = torch.zeros(width,kdim,dtype=torch.float64)
    state = torch.cat((torch.zeros(width,kdim), eye.float()/memory21.RIDGE)).unsqueeze(0)
    max_s=max_p=max_skew=0.
    min_eig=float("inf")
    for j in range(steps):
        k, v, b = keys[j], values[j], beta[j]
        state=memory21.ridge_update(state,k[None],v[None],b[None])
        kd,vd,bd=k.double(),v.double(),b.double()
        gram=gram+bd*torch.outer(kd,kd)
        cross=cross+bd*torch.outer(vd,kd)
        # Direct normal-equation solves with no rank-one inverse update in the reference.
        rhs=torch.cat((cross.T,eye),dim=1)
        direct=torch.linalg.solve(gram,rhs)
        s,p=state[0,:width].double(),state[0,width:].double()
        max_s=max(max_s,maximum(s,direct[:,:width].T))
        max_p=max(max_p,maximum(p,direct[:,width:]))
        max_skew=max(max_skew,maximum(p,p.T))
        min_eig=min(min_eig,float(torch.linalg.eigvalsh(p)[0]))
    batch_gram=memory21.RIDGE*eye+keys.double().T@(beta.double()[:,None]*keys.double())
    batch_cross=(values.double()*beta.double()[:,None]).T@keys.double()
    batch_s=torch.linalg.solve(batch_gram,batch_cross.T).T
    final_max=maximum(state[0,:width],batch_s)
    result=dict(case=name,seed=seed,steps=steps,value_width=width,key_dimension=kdim,
                zero_weight_writes=int((beta==0).sum()),direct_solves=steps,
                maximum_S_error=max_s,maximum_P_error=max_p,maximum_P_skew=max_skew,
                minimum_P_eigenvalue=min_eig,final_batch_S_error=final_max,
                final_ridge_gram_condition=float(torch.linalg.cond(batch_gram)))
    if (max(max_s,final_max)>LIMITS["ridge_state"] or max_p>LIMITS["ridge_inverse"] or
            max_skew>LIMITS["inverse_symmetry"] or min_eig<=0):
        raise ValueError(("Recursive ridge disagrees with its reference",result))
    return result


def run(paths):
    if platform.python_implementation()!="CPython" or platform.python_version()!=VERSION or str(torch.__version__)!=TORCH:
        raise RuntimeError("This receipt pins CPython "+VERSION+" and CPU PyTorch "+TORCH)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    inherited=json.loads((memory21.LEGACY/"results"/"freeze.json").read_bytes())
    files={"audit_math21.py":HERE/"audit_math21.py","memory21.py":HERE/"memory21.py",
           "memory20.py":memory21.LEGACY/"memory20.py","freeze.json":memory21.LEGACY/"results"/"freeze.json"}
    out={"schema":"interference-equation-audit-1","base_commit":"a1d81273d68ecc4a0ad5ed2ce1139f2095c18879",
         "python":VERSION,"torch":TORCH,"cpu_threads":1,"generator_base_seed":SEED,"limits":LIMITS,
         "source_sha256":{k:hashlib.sha256(v.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                          if v.suffix==".py" else digest(v) for k,v in files.items()},
         "source_hash_convention":"Python source normalized to LF; JSON and private checkpoints hashed as bytes",
         "checkpoints_sha256":PINS,"parity":[]}
    for ss,commitment in PINS.items():
        source_path=paths[ss]
        if digest(source_path)!=commitment or inherited["checkpoints"][ss]["sha256"]!=commitment:
            raise ValueError("Unexpected private v2 checkpoint hash for seed "+ss)
        model=memory21.memory20.Memory.load(source_path)
        if model.width!=2048 or model.kind!="additive-gated" or model.seed!=int(ss):
            raise ValueError("Unexpected checkpoint shape or identity")
        for source_name,source in (("fresh_initialization",memory21.memory20.Memory(model.width,"additive-gated",int(ss))),
                                   ("archived_selected",model)):
            out["parity"].append({"source":source_name,**parity(source,int(ss))})
    out["ridge"]=[ridge_case("full_width",16,2048,SEED+1),
                  ridge_case("overcomplete",256,31,SEED+2),
                  ridge_case("long_near_collinear",1536,8,SEED+3)]
    out["status"]="PASS"
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for seed in PINS:
        p.add_argument("--checkpoint-"+seed,required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new receipt destination")
    result=run({s:getattr(args,"checkpoint_"+s) for s in PINS})
    with args.out.open("x",encoding="utf8",newline="\n") as fp:
        json.dump(result,fp,indent=2,sort_keys=True,allow_nan=False)
        fp.write("\n")
    print("PASS: archived checkpoint parity, direct ridge solves and additive superposition")


if __name__=="__main__":
    main()
