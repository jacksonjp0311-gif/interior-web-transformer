# Write-time native alignment

## Target geometry at STORE

Let $W$ be the frozen output matrix, $D$ the diagonal matrix of learned final RMS multipliers, and $H$ the hidden width. The native bias-free logits of residual $z$ are

$$
\ell_j(z)=\frac{a_j^\top z}{\rho(z)},\qquad
a_j=D w_j,\qquad \rho(z)=\sqrt{\|z\|_2^2/H+\epsilon}>0.
$$

Every output shares this denominator. A strict ordering therefore depends only on the numerator. The achieved margin in native logit units still depends on $\rho$. The worker verifies each returned direction using the actual normalized head across the full vocabulary.

The fixed grammar exposes the token $y$ at the last position of the incoming chunk. Encoder B takes the unit direction of $a_y$. Encoder C starts with B and searches for a robust output direction. At READ the target token, rival sets, solver steps and certificates are unavailable. A silent zero value is retained for an unnormalizable zero row in B. The C solver can still test another direction for such a target. The original A representation is measured separately via its frozen encoder.

Define $d_j=(a_y-a_j)/\|a_y-a_j\|_2$ for each nonzero difference. An identical effective row always ties the target in exact arithmetic, making strict victory impossible for that target. A zero difference contributes a vacuous inequality to the stated optimization. Consequently we count duplicates explicitly, assign zero strict radius and distinguish the runtime's token-order tie break from a strict win.

For a target without duplicates, solve

$$
\gamma_*=\max_{\|v\|_2\le1}\min_{j\ne y}d_j^\top v.
$$

The unit ball includes zero. For any feasible direction $v$ with achieved minimum $\gamma>0$, every perturbation $p$ satisfying $\|p\|_2<\gamma$ preserves a strict win because $d_j^\top(v+p)\ge\gamma-\|p\|_2>0$. The radius is a Euclidean distance to a decision boundary. Its numerical value differs from the logit lead over the strongest native competitor. A token at a tied maximum has no positive strict radius.

## A bound in each direction

Let $K$ be the convex hull of all $d_j$ and let $u$ minimize $\|u\|_2$ in $K$. For any unit-bounded $v$ and any convex combination $x=\sum_j p_jd_j$,

$$
\min_j d_j^\top v \le x^\top v \le \|x\|_2.
$$

The closest point satisfies $(d_j-u)^\top u\ge0$ for every $j$, by differentiating the squared norm on the segment from $u$ to $d_j$. Thus if $u\ne0$, $v=u/\|u\|_2$ attains at least $\|u\|_2$, which proves equality. If $u=0$, the optimum is zero by the upper bound and feasibility of $v=0$. This argument gives the equivalent simplex optimization

$$
\gamma_*^2=\min_{p\ge0,\ \mathbf1^\top p=1}p^\top Gp,\qquad G_{ij}=d_i^\top d_j.
$$

Only a small rival subset is needed to produce an upper bound. Any nonnegative weights summing to one on that subset remain a valid convex combination over the whole vocabulary. An exhaustive scan of a proposed direction gives a lower bound. A small observed gap supplies a numerical optimality check even if the reduced solver did not satisfy an internal termination test.

The implementation adds up to 12 worst normalized rivals per round, for at most 12 rounds. Each reduced simplex solve uses at most 192 active-set iterations with a least-squares fallback on singular systems. The best observed full-scan direction, initially B, is retained. A rounding-guarded gap at most $10^{-4}$ with a strict verified winner qualifies as converged. A verified positive radius with a larger gap is reported as a lower bound alone. A stalled or numerically unsuccessful search yields no impossibility claim. A trivial upper bound of one applies even if no support has yet been found.

## Numerical checks and storage cost

The frozen fp32 rows and RMS multipliers are multiplied in fp64. The solver shares one immutable effective matrix and its squared row norms. At vocabulary size 248,320 and width 2,048 this additional working memory occupies $8\times248320\times2049=4{,}070{,}461{,}440$ bytes. The standalone B deployment only multiplies the observed rows. The deployed C path pays for B, the search and the exhaustive checks. Setup, self-contained requests and instrumented batch costs are reported separately. No new tensor travels between chunks in the per-stream state.

To check the actual fp32 direction, first shrink any rounded norm above one. With $s_j=\|a_y\|^2+\|a_j\|^2$ and $\eta=32H\epsilon_{\rm fp64}$, form the squared difference $t_j=s_j-2a_y^\top a_j$. Recompute $t_j$ from the explicit row difference when $t_j\le 8\eta s_j$. For a positive certificate the worker takes the minimum over all nonduplicate rivals of

$$
\frac{a_y^\top v-a_j^\top v-\eta\sqrt{s_j}}{\sqrt{t_j+\eta s_j}}.
$$

The subtraction and denominator padding are conservative dot-product guards in ordinary finite double arithmetic. The same scale $\eta$ pads the convex-combination norm before capping the upper bound at one. Reported certificates are numerical checks. Formal interval arithmetic and cross-platform bit equivalence are outside the experiment. We require a strict native win and maximum absolute disagreement between projected and measured full logits at most 0.001. A first-place tie from deterministic argmax fails this test.

The archive records block minima, native rival maxima, greater and equal counts, the closest inequality, and the active simplex weights and pairwise cosines rounded to 12 decimal places. The independent verifier reconstructs the extrema and tie-aware rank across disjoint blocks of 4,096 vocabulary rows. It also reconstructs the dual squared norm without the solver. Regenerating the frozen rows and block statistics requires the original local assets. [Solver](geometry24.py) · [Numeric replay](verify_geometry24.py)

## Retrieval and native expression after reset

Stored directions use the existing compatible value scale. With ridge key $k$ and write confidence $\beta$, the stream state follows

$$
g=\frac{\beta Pk}{1+\beta k^\top Pk},\qquad
S'=S+(v_{\rm stored}-Sk)g^\top,\qquad P'=P-gk^\top P.
$$

For offline diagnosis only, decompose the actual retrieval $r$ against the bounded direction $v$ as $r=cv+e$, using $c=(r^\top v)/(v^\top v)$ for nonzero $v$. The residual $e$ is orthogonal to $v$. A zero vector receives no strict certificate. A positive $c$ and $\|e\|_2<c\gamma$ imply a strict target win for the raw retrieval. For the blend $z=b h+\alpha r$ and $\alpha>0$, the condition

$$
\|b h+\alpha e\|_2+\|\Delta_{\rm fp}\|_2<\alpha c\gamma
$$

suffices for the strict ranking of the rounded residual, where $\Delta_{\rm fp}$ is the observed discrepancy between the reconstructed blend and the actual residual. Setting $b=1$ gives the direct reader condition. The inherited nonlinear reader has its own measured native outcome. The same inequality for A describes its direct control only. An unmet sufficient condition leaves the ordering unresolved. The recorded normalized head, retrieval and blend interventions decide actual success. [Offline diagnostics](diagnose24.py) · [Deployed reader](reader24.py)
