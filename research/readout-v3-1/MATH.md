# v3.1 · Can one scalar support recall and preserve language?

[Offline computation](geometry31.py) · [Study inputs](diagnostic31.py) · [Software fixtures](test_geometry31.py)

The diagnostic starts after the frozen bank, address, route and next-token residual have been computed. The stored value and the ordinary continuation target enter only this offline analysis. The development sweep and the replay of historical errors do not set a gain for generation. The fresh evaluation compares the two frozen readers.

## Full-vocabulary winning region

Let $h$ be the final residual before RMS normalization, $r$ the retrieved vector, $D$ the diagonal matrix of final RMS multipliers, and $W$ the frozen bias-free head. For width $d$ and the loader's positive $\varepsilon$, define $A=WDh$ and $B=WDr$. For an additive strength $b$,

$$
L_i(b)=\frac{A_i+bB_i}
{\sqrt{(\|h\|^2+2b\,h^\top r+b^2\|r\|^2)/d+\varepsilon}}.
$$

The denominator is shared and strictly positive. For target $y$ and every other vocabulary ID $i$, write $c_i=A_y-A_i$ and $s_i=B_y-B_i$. The target wins precisely when

$$
c_i+b s_i \begin{cases}
>0 & i<y,\\
\ge 0 & i>y.
\end{cases}
$$

The strict inequality for a smaller ID follows from the first-index tie rule in [the native generator](../ordered-v2-5/ordered25.py). Every positive slope imposes a lower bound $-c_i/s_i$ and every negative slope an upper bound. A zero slope either rules out the target for all strengths or adds no constraint. Intersect all half-lines with the allowed closed domain. At a common endpoint any strict constraint makes the endpoint open. A singleton survives only when both endpoints are closed. An empty intersection rules out a scalar solution in this domain for this residual and direction. The raw direction can lose at infinity and still win on a finite interval.

## Physical limits and historical comparison

For the [v3.0 controller](../qualification-v3-0/controller30.py) the applied coefficient is $b=g\alpha$. The diagnostic relaxes the controller to the full physical domain

$$
0 \le b \le C(h,r)=\min\left(16,\frac{4\|h\|}{\max(\sqrt{2048},\|r\|)}\right).
$$

The actual open gate may give a smaller gain. An inactive route yields $b=0$. A feasible point above the observed gain is an offline counterfactual. Success there does not establish that the controller can choose it without an answer label.

The [historical blend](../alignment-v2-4/reader24.py) used by [v2.6](../mutable-v2-6/mutable26.py) produces $z=ch+\alpha r$ with positive background $c$. Its effective strength for argmax is $\alpha/c$. Recovering actual logits requires

$$
L^{26}=\frac{cA+\alpha B}{\sqrt{\|ch+\alpha r\|^2/d+\varepsilon}}.
$$

Dividing numerator and denominator by $c$ changes the effective RMS epsilon to $\varepsilon/c^2$. The historical radius constrains $\|(c-1)h+\alpha r\|\le4\|h\|$. The effective strength can exceed $C$ while respecting that radius. We check the actual blended displacement relative to $\|h\|$ with an absolute ratio allowance of $10^{-5}$. The historical counterfactual applies this blend to the same $h,r$ as v3.0. A separate end-to-end replay includes the original role selector, writer and membership checks.

## Numerical audit

The runtime rejects a biased head. We project the actual frozen fp32 vocabulary rows and RMS multipliers in fp64, in blocks of 4,096 rows. There is no second full fp64 copy of the head. The interval computation is exact in real arithmetic with fp64 estimates of the coefficients and intersections. A computed endpoint should not be treated as a certified floating-point transition. The archive records `[rival ID, intercept difference, slope difference]` for binding rivals and selected direct comparisons, plus SHA-256 of $A$ followed by $B$ in little-endian fp64 vocabulary order. This permits arithmetic checks on the reported support. A full check against every omitted rival requires the frozen runtime. Projection hashes can depend on floating-point reduction order.

For each row we compare full predicted logits against direct fp32 native forwards at the observed gain, cap and historical blend. For any feasible interval we also test its midpoint. For each binding rival endpoint we test its nearest fp32 value and adjacent fp32 values, clipped to the domain. When the interval is narrower than a floating-point step, its midpoint can round to an endpoint. We retain the realized gains and outcomes. The reported native margin is the target logit minus the largest competing logit in nats. The native NLL uses fp64 log-sum-exp on the direct logits.

For maximum absolute logit discrepancy $e$, the predicted advantage of the predicted winner over the observed winner can be at most $2e$. We record disagreements, flag target margins within $2e+10^{-10}$ of a tie and check both this winner-deficit bound with $10^{-10}$ slack and the inherited strict $e<0.005$ tolerance. The native forward decides the observed winner. No tolerance converts an incorrect native answer to a hit.

For historical failures check routing and membership first, then the isolated head winner on $r$, then the limiting rivals and the measured answer margin at the actual gain. A correct isolated direction, active route and observed gain below a feasible window with a higher native winning probe localize an immediate competition loss. This result concerns the first token on the replayed input. It does not certify later tokens or language preservation.

## Paired development sweep

For each frozen fit, pair the 12 development reversal groups at assignment zero, question zero with the first 12 ordinary prompts in order. The two fits reuse these contexts. At each fraction $f=k/64$, $k=0,\ldots,64$, compute $b_i=fC(h_i,r_i)$ in fp32. Apply exactly this scalar to the paired prose residual $u_i$ with the same $r_i$. Record the prose cap separately. A transplanted query gain may exceed it. Re-clipping would change the intervention.

For ordinary target $t_i$, let $\ell_i(b)=\log\sum_j\exp L^{\rm prose}_{ij}(b)-L^{\rm prose}_{it_i}(b)$, with $u_i$ replacing $h_i$. Report $\delta_i(f)=\ell_i(b_i)-\ell_i(0)$ in nats. RMS normalization and competing slopes permit turns in this curve. Record every contiguous run of sampled indices meeting the loss ceiling and every run also giving a native target win. A pair is flagged as nonmonotonic when its adjacent differences include both a rise and a fall greater than $10^{-5}$ nats in magnitude. Additional probes evaluate prose loss at observed, midpoint and binding boundary gains where available. These answer-informed probes are separate from the common grid.

For each fit and common fraction, require at least 90% first-token hits and a paired excess mean with upper 95% interval endpoint at most 0.25 nats. Resample the 12 whole pairs with replacement using the same 10,000 NumPy PCG64 draws at every fraction, seed 31055. Take the 2.5th and 97.5th percentiles of the means. All runs are inclusive integer index pairs. The comparison is pointwise and descriptive. It gives no simultaneous guarantee over the grid, no exclusion of unsampled points, and no qualification of a prompt-specific policy. The registered forced-language and free-running sequence gates on fresh panels remain separate.
