# v3.2 · Probability and native feasibility on development queries

[Offline computation and portable support checks](frontier32.py) · [Synthetic fixtures](test_frontier32.py) · [Inherited native geometry](../readout-v3-1/MATH.md)

## Two different preservation requirements

This diagnostic asks whether **every possible token** retains at least a fraction $\kappa=\exp(-0.25)$ of its original probability on a fixed memory query. It is deliberately stronger on that query than an average loss criterion. The study's forced preservation gate separately assesses **actual continuation targets on unrelated prose**, with a genuine read transplanted from a memory request. A proof or counterexample for one question cannot decide the other. The diagnostic takes place after computing the frozen development residual and read. It has no role in inference, selection or sealed generation.

## Probability mixture

Let $p$ and $m$ be the softmax distributions of the ordinary and historical B_gate forwards on the same current input. For $q=(1-\alpha)p+\alpha m$, $0\le\alpha<1$, and any token $t$ of positive baseline probability,

$$
\Delta\mathrm{NLL}_t=\log p_t-\log q_t\le -\log(1-\alpha).
$$

Thus $0\le\alpha\le a=1-\kappa=0.22119921692859512\ldots$ suffices for the 0.25-nat bound. The bound is tight in the limit $m_t/p_t\to0$. Larger coefficients could be safe for particular distributions. The reference uses only the guaranteed interval.

For observed development answer $y$, every rival $j$ imposes the affine constraint

$$
c_j+\alpha d_j>0,\qquad c_j=p_y-p_j,\qquad d_j=(m_y-m_j)-c_j .
$$

A positive slope gives a lower bound $-c_j/d_j$ and a negative slope gives an upper bound at the same root. A zero slope with nonpositive intercept blocks strict victory. Intersect all bounds with $[0,a]$. Report both strict uniqueness and the runtime's first-index argmax rule, which permits equality only against $j>y$. A tied endpoint is included only when all binding constraints allow equality. A singleton can be feasible under the latter rule. We also evaluate the actual reference mixture at $a$ and record the winner, margin, worst token and largest excess loss. This offline reference produces no deployed tokens.

### A test independent of the chosen memory distribution

Every candidate distribution satisfying the pointwise condition can be written $q=\kappa p+(1-\kappa)s$ with $s$ a probability vector. All target margins are jointly maximized by placing the entire free mass at $y$. Thus $q^\star=\kappa p+(1-\kappa)e_y$ gives an exact feasibility test over **all** distributions obeying that floor. Strict victory requires

$$
\max_{j\ne y}p_j-p_y<\exp(0.25)-1 .
$$

At equality the same ID rule applies. This construction uses the desired token for an impossibility test only. Failure excludes all pointwise-safe distributions on this baseline, whereas success does not supply an answer-blind implementation.

## What can be proved about a fixed native read direction?

For the frozen linear head $W$ and RMS multiplier $D$, set $A=WDh$, $B=WDr$, $c=\mathrm{mean}(h^2)+\varepsilon$, $d=\mathrm{mean}(hr)$ and $e=\mathrm{mean}(r^2)$. Then

$$
L_i(b)=\frac{A_i+bB_i}{\sqrt{c+2db+eb^2}} .
$$

The denominator is strictly positive. Apply the same intersection procedure to the unnormalized score differences over the actual additive range

$$
0\le b\le\min\left(16,\frac{4\lVert h\rVert_2}{\max(\sqrt{2048},\lVert r\rVert_2)}\right).
$$

This compares the underlying additive interface with every scalar in its physical domain, including scalars a particular frozen controller would never choose. B_gate also attenuates the base residual. We use its actual two coefficients and actual forward for $m$.

**A sufficient all-strength exclusion test.** For a feasible winning interval take its closure $I$, including any open endpoints. Write $H(p)=-\sum_j p_j\log p_j$. Nonnegativity of $\mathrm{KL}(p\|\mathrm{softmax}(L))$ implies $\log\sum_j\exp L_j\ge H(p)+\sum_j p_jL_j$. Hence for each token $i$,

$$
\begin{aligned}
\Delta_i(b)&=\log p_i+\log\sum_j\exp L_j(b)-L_i(b)\\
&\ge H(p)+\log p_i+\frac{u_i+b v_i}{\sqrt{c+2db+eb^2}}=F_i(b),\\
u_i&=\mathbb E_p A-A_i,\quad v_i=\mathbb E_p B-B_i .
\end{aligned}
$$

The derivative of the varying term has numerator $(v_i c-u_i d)+(v_i d-u_i e)b$ and positive denominator $(c+2db+eb^2)^{3/2}$. The global minimum over $I$ occurs at an endpoint or the sole interior stationary point, with constant terms covered by endpoints. Compute

$$
C=\max_i\min_{b\in I} F_i(b)\ \le\ \inf_{b\in I}\max_i\Delta_i(b).
$$

If $C>0.25$, the limiting token alone excludes every winning scalar in that interval. The computation flags exclusion only above $0.25+10^{-8}$. An empty winning interval already excludes recall along that direction. For any remaining interval we test actual native forwards at zero, the midpoint and the physical cap. A winning forward with every excess at most 0.25 is a witness. Failure to find a witness with an inconclusive lower bound remains unresolved. This analysis does not assume monotonicity and does not repeat a gain sweep.

## Numerical and evidence limits

The full CPU head runs in fp32. Probabilities use fp64 log-softmax on these logits. A baseline underflow to zero invalidates the probability calculation. Native affine coefficients are recomputed in fp64 from frozen fp32 rows in chunks. We compare the expansion to direct normalized logits at the three native checks and B_gate, retaining the realized coefficients. Maximum absolute error must be below 0.005 and a differing winner's predicted deficit may be at most twice the measured error plus $10^{-10}$. The interval and exclusion proofs concern real arithmetic on a fixed head and direction. The small exclusion slack is a reporting convention, without a directed-rounding guarantee for all possible native fp32 executions. Endpoints near ties require caution.

Each receipt contains limiting rivals, target probabilities, a worst-loss witness, the analytic certificate's sufficient statistics where available, and a hash of the full $p,m,A,B$ arrays concatenated in that order as little-endian fp64. The portable recount rechecks the supplied inequalities, endpoints, selected rivals, certificate minimum and recorded forward errors. It cannot recover omitted vocabulary rows from a digest. A full numerical verification requires the original frozen local runtime. Distinct claims remain separate for the unrestricted probability reference, the additive line, the B_gate forward and end-to-end qualification.
