"""Evaluate the geometry after the deployment calls, without changing any prediction."""
import torch
from reader24 import direct
from geometry24 import _bounded_unit


def rank_rows(logits, ids):
    out = []
    for z,y in zip(logits,ids,strict=True):
        target = float(z[y])
        rank = 1+int((z>target).sum())+int((z[:y]==target).sum())
        others = z.clone()
        others[y] = -torch.inf
        rival = int(others.argmax())
        out.append(dict(winner=int(z.argmax()), rank=rank, target_logit=target,
                        rival=rival, rival_logit=float(z[rival]), margin=target-float(z[rival])))
    return out


def targets(model, groups, steps, q, facts, view):
    loc = [next(i for i,k in enumerate([key for key in g["order"] if key<facts]) if k==q)
           for g in groups for _ in range(2)]
    here = [steps[j] for j in loc]
    chunks = [tuple(step["tokens"][i]) for i,step in enumerate(here)]
    observed = [seq[-1] for seq in chunks]
    parent = view.parent
    if view.family == "A":
        # A's learned value depends on both anchors and the seed. Measure its
        # unit direction separately. None of this is available to the reader.
        keys = torch.stack([step["input_key"][i] for i,step in enumerate(here)])
        lexical = torch.stack([step["anchor"][i] for i,step in enumerate(here)])
        vectors = model.stored_direction(keys, lexical)
        units = _bounded_unit(vectors)
        missing = [i for i,c in enumerate(chunks) if (model.seed,c) not in parent.a_diagnostics]
        if missing:
            checks = parent.geometry.diagnose([observed[i] for i in missing],vectors[missing])
            for i,check in zip(missing,checks,strict=True):
                parent.a_diagnostics[model.seed,chunks[i]] = (units[i].clone(),check)
        data = [parent.a_diagnostics[model.seed,c] for c in chunks]
        return observed, torch.stack([x[0] for x in data]), [x[1] for x in data], [None]*len(here)
    entries = [parent.aligned[c] for c in chunks]
    units = torch.stack([step["anchor"][i] for i,step in enumerate(here)])
    return observed, units, [x["evidence"][view.family] for x in entries], [x["index"] for x in entries]


@torch.no_grad()
def diagnose(model, groups, state, steps, q, keys, h, z, view, facts):
    rt = view.parent.runtime
    ids, units, directions, indices = targets(model,groups,steps,q,facts,view)
    r = model.retrieve(state,keys)
    if model.arm == "A":
        ctrl, alpha, background = direct(r,h,model.value_norm)
        control = "A_direct"
        blended = ctrl
    else:
        ctrl = model.source.query(state,keys,h)
        control = view.family+"_inherited"
        blended,alpha,background = model.blend(r,h)
        if not torch.equal(z,blended):
            raise ArithmeticError("Recomputed blend disagrees with deployed output")
    # The unattenuated blend holds the actual read coefficient constant.
    gain_only = h + alpha*r
    stacked = torch.cat((r, ctrl, gain_only))
    raw, other, gain = [rank_rows(logits,ids) for logits in rt.head(stacked).chunk(3)]
    v = units.double()
    rr = r.double()
    hh = h.double()
    dot = (rr*v).sum(1)
    c = dot / v.square().sum(1).clamp_min(1e-30)
    e = rr - c[:,None]*v
    perturb = background.double()*hh + alpha.double()*e
    rows = []
    for i, (direction,index) in enumerate(zip(directions,indices,strict=True)):
        gamma = direction["gamma"]
        cn = float(c[i])
        error = float(e[i].norm())
        al, bg = float(alpha[i]), float(background[i])
        perturbation = float(perturb[i].norm())
        reconstructed = bg*hh[i] + al*rr[i]
        drift = float((reconstructed-blended[i].double()).norm())
        # Include native fp32 summation error when testing a strict sufficiency inequality.
        clean = cn > 0 and gamma > 0
        rows.append(dict(token=ids[i], geometry_index=index, gamma=gamma,
            direction_certified=direction["certified"], direction_rank=direction["rank"],
            direction_winner=direction["winner"], direction_margin=direction["native_margin"],
            v_norm=float(v[i].norm()), r_norm=float(rr[i].norm()), rv_dot=float(dot[i]),
            c=cn, error_norm=error, cosine=float(torch.nn.functional.cosine_similarity(v[i],rr[i],dim=0)),
            alpha=al, background=bg, h_norm=float(hh[i].norm()), he_dot=float(hh[i]@e[i]),
            perturbation_norm=perturbation, blend_roundoff=drift,
            raw_sufficient=clean and error < cn*gamma,
            blend_sufficient=clean and al > 0 and perturbation+drift < al*cn*gamma,
            blend_arm="A_direct" if model.arm=="A" else model.arm,
            retrieval=raw[i], control_arm=control, control=other[i], gain_only=gain[i]))
    return rows
