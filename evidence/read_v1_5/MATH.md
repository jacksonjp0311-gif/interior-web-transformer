# First-read map and interventions

## What the frozen splice computes

The reset query is the single token 100. Its residual $h\in\mathbb{R}^{2048}$ after decoder layer 7 is common to the incoming-bank conditions in exact arithmetic. The first seven frozen layers cannot see the incoming packets. The instrumentation uses the real first splice. When extracting reference features it may reuse the pre-read residual of the common query and call that splice directly, since it is the first point of packet access. Native interventions continue through all later frozen layers and ordinary packet boundaries. Each input lane has a separate $64\times2048$ bank $P$.

The query chunk also writes. The first splice's single-token prefix mean is $h$. It computes raw write logits $W_a h$, selects the largest four entries after temperature scaling by 5 and applies softmax on those four. Let $w_j$ be the resulting sparse weights, $v=W_v h$ the write value and $d_j=w_jv/\max(1,\lVert w_jv\rVert_2)$ the capped deposit row. The bank immediately **after** this write is

$$B=0.9P+0.1d.$$

On this same reset query, the first-write address logits, selected write slots, weights and deposit can be identical within a twin. None of these tensors by itself measures whether $P$ contains the cue. The write is included to locate exactly which bank the dense read receives.

With $q=W_q h$, the read uses **all** packet slots. Its scaled raw address logits, attention weights, mixture and injection are

$$r_j=q^\top B_j/\sqrt{2048},\qquad
\alpha_j=\exp(r_j)/\sum_k\exp(r_k),\qquad
m=\sum_j\alpha_j B_j,\qquad o=W_Om.$$

The projected read is cast to the residual's dtype and added to $h$. The splice applies no additional normalization to this residual addition. The $\sqrt{2048}$ scale belongs to the read logits. The top-four selection belongs to the write. The study records both sets of logits and weights. The enrolled readout of a complete bank or deposit uses its normalized slot sum; this observational preprocessing is separate from the model's own computation. [Instrumentation](channel.py)

## Separating bank content from routing changes

For two conditions $a,b$ at the identical query, define $\Delta B=B_a-B_b$, $\Delta\alpha=\alpha_a-\alpha_b$, $\bar B=(B_a+B_b)/2$ and $\bar\alpha=(\alpha_a+\alpha_b)/2$. Row-vector notation below treats $\alpha B$ as the weighted sum over rows. Expanding the two products gives the exact symmetric identity

$$m_a-m_b=\underbrace{\bar\alpha\,\Delta B}_{C}
                +\underbrace{\Delta\alpha\,\bar B}_{R}.$$

$C$ is the difference in bank content with routing averaged across the pair. $R$ is the difference in routing with content averaged across the pair. Exchanging $a,b$ changes the sign of both terms. The two marginal effects and their interaction depend on the chosen comparison. In particular, directly decomposing own minus donor differs in general from subtracting the two component records made against zero, even though either method reconstructs the same total contrast. On this common first query the write deposit is independent of $P$ in exact arithmetic, giving $\Delta B=0.9\Delta P$.

The projection is linear and bias-free, so the projected difference is $W_OC+W_OR$. Its squared norm is $\lVert W_OC\rVert^2+\lVert W_OR\rVert^2+2\langle W_OC,W_OR\rangle$. Record the Euclidean norms, cross-dot products, per-coordinate reconstruction errors, Jensen–Shannon divergence of $\alpha$ (natural logarithms) and top-write-slot Jaccard overlap. Reconstruction uses float64 calculations on actual captured tensors; compare it with the original execution-precision mixture and projected-output differences. A norm has no cue-specific sign. The paired reader margin separately tests whether a contrast points toward the correct identity. [Tensor fixtures](test_channel.py)

## First-boundary interventions

Let $\alpha_0$ be the natural attention at a zero **incoming** bank on the same query. Its outgoing bank still includes the ordinary query write. Let $L=\lVert o_0\rVert_2$ be the norm of that zero-incoming-bank natural projected injection. For each alternative vector $u$, the raw condition injects $u$. The matched condition injects $L u/\lVert u\rVert_2$ when $\lVert u\rVert_2>0$; a zero vector stays zero. Every arm and cue uses the same $L$. For the packet-reading arms, the pre-read residual is $h$. The intervention replaces only the first injection unless the outgoing bank is explicitly changed. Later reads, writes and the native output head execute ordinarily.

| Mode | Raw injected vector | Bank passed to the next splice |
|---|---|---|
| Ordinary | $W_O(\alpha B)$ | Actual $B$ |
| Shared routing | $W_O(\alpha_0 B)$ | Actual $B$ |
| Uniform routing | $W_O(\sum_j B_j/64)$ | Actual $B$ |
| Labeled oracle | $W_O B_{j_c}$ for the target's enrolled slot | Actual $B$ |
| Query-write bypass | $W_O(\mathrm{softmax}(qP^\top/\sqrt{2048})P)$ | $P$ unchanged at this splice |
| Identity projection | $m$ directly in residual coordinates | Actual $B$ |
| Intact-residual patch | $h_{\rm intact,last}-h_{\rm reset}$, measured on untouched Qwen at layer 7 | Ordinary updated bank on the common zero-incoming path |

The query-write bypass removes both the 0.9 decay and the added first query deposit. It changes the state consumed by later splices in addition to the first mixture. The identity intervention is defined because the mixture and residual both have width 2,048. A norm-matched identity intervention tests the effect of retaining the mixture direction in residual coordinates at a fixed injection magnitude. These identity and patch paths need not be typical residual perturbations of the model.

For the oracle, let $P^{(t)}_{c,j}$ be slot $j$ of the incoming bank for reference cue $c$ in prototype context $t\in\{1,2\}$. First subtract the across-cue mean of the slot within each context. Average the two centered vectors, then choose the slot with largest Euclidean norm for that cue, resolving ties in favor of the lowest slot index. Freeze one such map per candidate alphabet and replication. Query-side oracle routing receives the target class explicitly. Apply that same recipient-specific slot choice to its own, donor and zero banks; recompute the donor oracle for the recipient. Oracle wins are conditional on this extra label. Only own-minus-control contrasts can separate additional bank dependence from effects the supplied label can produce by itself. This ceiling tests the stated routing rule only.

The untouched intact residual includes ordinary-context influences from the earlier history at the same final query token. For the patch, the incoming bank is zero in **all three** conditions. The own patch uses the recipient's intact-minus-reset displacement, the donor patch uses its twin's, and the zero patch uses no displacement. Both packet state and query position are common at the first patch boundary. Later state can diverge as a consequence of the changed residual. A patch effect shows what the frozen suffix can do with this context-derived residual at that splice. It supplies no evidence that the natural bank reader produces that vector. [Study protocol](PROTOCOL.md)
