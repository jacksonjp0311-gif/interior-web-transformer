# Write-time alignment and gate development

All five candidate systems start from the same two frozen v2.2 D checkpoints. A runs each original D unchanged. B and C use the observed value token's native geometry at STORE. All five use the original key and query maps and original lexical context for the write-confidence computation. Only the values entering the ridge update differ at STORE. The learned A value uses its own original key-dependent correction. B and C multiply their unit directions by $V=\sqrt{2048}$, the original value norm. If a direction is exactly zero because geometry was unresolved, the writer receives zero.

Each stream carries only the fp32 matrix and inverse covariance. Their exact size is $(2048+62)\cdot62\cdot4=523{,}280$ bytes. The development cache shares frozen computation across trials using identical current chunks. It is external measurement infrastructure. Cache-free inference recomputes the current direction during each STORE. No target ID, geometry lookup, historical tokens or candidate set enters the deployed READ. [Reader](reader24.py) · [Stream implementation](store24.py)

## Read interfaces

Let $h$ be the reset query residual and $r$ the addressed read in the original value units. At both B and C, the direct blend uses

$$
\alpha_0=\frac{4\|h\|_2}{\max(V,\|r\|_2)},\qquad z=h+\alpha_0r.
$$

Each gated arm learns just two scalars, $\ell=\log\tau$ and $u$, initialized to $\log(0.30)$ and 1. Put $q=\|r\|_2/V$ and $g=q^4/(q^4+\exp(4\ell))$. The proposed change is $d=g\alpha_0r-g\sigma(u)h$. Scale the entire change by $f=\min(1,4\|h\|_2/\max(\|d\|_2,10^{-12}))$. The effective read is

$$
z=(1-fg\sigma(u))h + fg\alpha_0r.
$$

The displacement norm is bounded by $4\|h\|_2$ in real arithmetic. Every aligned arm recovers $h$ exactly at $r=0$. For diagnostics, A also receives a direct-blend counterfactual and B/C can be read by the inherited controller on the same actual state. The five primary candidates and the extra expression diagnostics have distinct roles. [Offline diagnostics](diagnose24.py)

## Training protocol

The fitter receives 64 train groups and 32 development groups. Each train update samples two groups in a deterministic, shuffled schedule per seed and includes both reciprocal assignments and every queried fact. All 14 fact-count, delay and noise conditions repeat eight times. One update for each of B_gate and C_gate uses the same groups, factual targets, donor banks and ordinary-language prompts. Seeds are 201 and 202. Each gate receives exactly 112 AdamW updates at learning rate 0.03, default moments and epsilon, zero weight decay and gradient norm clipping at 1. The frozen A, B_direct and C_direct receive zero updates.

The objective is full native mean next-token cross-entropy plus the mean one-logit hinge on each crossed assignment's weakest margin, plus 0.4 times the mean donor hinge, plus 0.5 times ordinary-language preservation. Each margin compares the true token with the highest other token across the whole normalized frozen vocabulary. Single-fact examples contribute zero joint hinge. The donor hinge penalizes a correct-bank target-minus-foil gap that exceeds its actual swapped-bank counterpart by less than one. Both reciprocal forwards participate in the gradient. Ordinary text uses the mean KL from the disabled native distribution to the carried distribution plus the mean positive increase in target NLL. Two training prompts per step use the first assignment's updated state for each sampled group. [Fitter](fit24.py)

## Decision rule

Progress measurements at steps 0 and 112 use the first 16 development groups. These cover one and two immediate facts and two facts after eight competing writes. A single selection uses the remaining 16 groups on those same conditions plus two facts after eight unrelated writes and after 32 unrelated or competing writes. The 32 development ordinary-language prompts use zero and carried banks. Each gate uses the inherited v2.3 definitions and limits on the applicable cells, separately within each seed. These are development measurements. Sealed qualification independently requires the full grid.

1. Keep the best available language pass status across both seeds, then the best available memory pass status across both seeds.
2. Among survivors keep those within $1/32$ of the highest worst-case joint accuracy over crossed cells and seeds.
3. Among those remaining retain every arm within $1/48$ of the highest mean individual native accuracy over all ranked cells and seeds.
4. Choose the first remaining arm in the fixed order A, B_direct, B_gate, C_direct, C_gate. The ties favor reusing A or the simpler unembedding direction.

The fixed step count and complete development selection are required before sealing. The freeze includes all ten checkpoint hashes. The development comparator choice does not relax any qualification gate. No scoring on A/B holdouts may change the nominated arm. [Independent replay](verify_fit24.py)

The offline replay checks group scheduling, donor alignment, labels, full-head CE arithmetic, joint and donor hinges, reported KL and target penalties, clipped gradients, the two-parameter Adam trajectory, candidate rankings, pointwise paired intervals, all validation gates and selected checkpoint identities. Full-vocabulary forward quantities, language KL scalars and gradient generation depend on the recorded native run. The optimizer replay uses those measured gradients and independently reconstructs the updates.
