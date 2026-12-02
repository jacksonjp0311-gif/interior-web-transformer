# Minimum displacement at Qwen’s final vocabulary head

Let $z$ be the final **normalized** answer-position residual from a genuine reset query. It includes Qwen’s learned output-normalization multiplier. The vocabulary head computes $\ell=Uz+b$. For any two tokens $y,f$, the exact native margin is $(u_y-u_f)^Tz+b_y-b_f$. The pinned local GGUF uses zero bias. The implementation and tests also cover affine heads with a nonzero bias. Applying a second RMS normalization would change the problem.

## Global target region

Fix the privileged target $y$ and a positive lead $\kappa=1$ logit above *every* other vocabulary item. For each $j\ne y$ define $a_j=u_y-u_j$ and $d_j=\ell_j-\ell_y+\kappa$. The oracle solves

$$
\min_v \tfrac12\|v\|_2^2 \quad\text{subject to}\quad a_j^Tv\ge d_j\quad\text{for every }j\ne y .
$$

The factor of one half leaves the minimizer unchanged. The intersection of these closed halfspaces is convex. When nonempty, it has a unique nearest point to the origin. Zero displacement is the solution when the reset vector already gives the required lead. Identical rows with $d_j>0$ certify infeasibility. Exhausting time, cuts or numerical iterations yields an unresolved result.

For any nonnegative dual vector $\alpha$, minimizing the Lagrangian over $v$ gives $v_\alpha=A^T\alpha$ and a lower bound $L(\alpha)=\alpha^Td-\tfrac12\|A^T\alpha\|_2^2$. If the full-vocabulary scan verifies that $v_\alpha$ is feasible, $P=\tfrac12\|v_\alpha\|_2^2$ is an upper bound. The archive reports both $\sqrt{2\max(0,L)}$ and $\sqrt{2P}$. A small duality gap certifies proximity to the true minimum independently of the coordinate-ascent stopping test.

The implementation adds up to eight currently violated rival constraints per round. A restricted dual coordinate step takes $\alpha_i\leftarrow\max(0,\alpha_i+(d_i+\epsilon-(AA^T\alpha)_i)/\|a_i\|^2)$ with $\epsilon=10^{-6}$ logit. The small offset helps produce a strictly feasible numerical candidate. **Dual bounds and reported feasibility always use the original unshifted $d$.** Every separation scan evaluates the full vocabulary against the current displacement using the dequantized coefficients in float64. The cache stores native fp32 coefficients once. Conversion to float64 proceeds in blocks of 4,096 rows.

Qualification requires maximum original constraint violation at most zero in the float64 scan and an objective gap no larger than $10^{-6}+2\cdot 10^{-4}\max(1,P)$ (roundoff floor $-10^{-9}$). Re-evaluation in the native float32 head must rank $y$ first with a lead of at least $\kappa-10^{-3}$. Before comparison, the head-only scores at the three captured residuals can be checked against the full model-forward logits, with the same winner and maximum error $10^{-3}$. The receipt stores each supplied comparison. Computation is bounded by 128 cuts, 32 cutting rounds and 1,000 restricted coordinate sweeps per round. The caller’s time check precedes full-vocabulary scans. Each completed case includes the finite-precision checks and the termination reason. [Oracle implementation](oracle19.py) · [Analytically solved and adverse fixtures](test_oracle19.py)

## Public certificate and interpretation

The sparse witness consists of active rival token IDs, nonnegative $\alpha$, original $d$ values and their Gram matrix $G=AA^T$. From those quantities alone, a reader can recompute $\|v_\alpha\|^2=\alpha^TG\alpha$, the lower bound and the objective gap. Rechecking feasibility against every unlisted rival requires the pinned vocabulary head and the same reset vector. Conditional reports of a blocked solve do not certify a minimum. A case records rank with deterministic ascending-token-ID tie breaking, native winner, best competing token, lead, and binary true-versus-foil margin when a foil is specified.

For each example compare $\Delta_{\mathrm{intact}}=z_{\mathrm{intact}}-z$ and $\Delta_{\mathrm{packet}}=z_{\mathrm{packet}}-z$ against the same oracle. Report their norms, ratios to the oracle norm, projections along the oracle unit vector, cosines, and observed native ranks/margins. Cosines are undefined for zero-length vectors. The natural intact direction may reach the target by a different combination of margins. Sharing a direction or magnitude with the oracle cannot establish sufficient displacement against every competing word.

This is an unrestricted Euclidean perturbation **after** normalization and uses the true target. The nearest feasible vector can lie outside the set of residuals attainable by a real packet write, read or pre-normalization network. Its length is a lower bound on the distance of any natural displacement that achieves the same all-vocabulary lead from that reset. Earlier-layer measurements must use the actual suffix forward, including normalization and all sequence interactions. Oracle results stay outside bridge selection and native memory claims.
