# Native bounded influence

[Probability reference and fixed-direction certificate](FRONTIER.md) · [Stopping](STOP.md) · [Implementation](influence32.py)

## Transforming a numerical read

Let $H=WD$ include the frozen RMS multipliers and let $r$ be the ordinary active-set ridge read. For the matrix of centered vocabulary rows $H_c$, set $C=H_c^\top H_c/|V|$ and $G=C+0.15\,\operatorname{mean}(\operatorname{diag} C)I$. Compute the Cholesky factor once without data or token labels. The direction $G^{-1}r$ minimizes $d^\top Gd$ at a fixed positive alignment with $r$ up to the scalar needed to meet that constraint, by the Lagrange multiplier equations. The quadratic is a variance under uniform vocabulary rows with a ridge penalty. It does not estimate prose NLL. Solve and rescale to $\|d\|=\|h\|$. Only a valid, confident member can inject.

Both alternatives use $z=h+td$ and the ordinary frozen head. The candidate displacement norm is at most $0.30\|h\|$. The full head scores all tokens without masks. A verifier sees the first step's displacement hash and the forced copy's hash. The vector itself is ephemeral offline instrumentation. No additional carried information is used for stopping or expression.

## Span policy

Write $s(x)=\sqrt{\operatorname{mean}(x^2)+\epsilon}$, $a=Hh/s(h)$, $b=Hd/s(h)$ and $R(x)=\max x-\min x$. By the reverse triangle inequality in the space augmented by the constant RMS epsilon coordinate, $|s(h+td)/s(h)-1|\le t$. If $\rho=s(h)/s(h+td)$ then $|\rho-1|\le t/(1-t)$ and $\rho\le1/(1-t)$. Thus

$$
R\!\left(\rho(a+tb)-a\right)\le \frac{t}{1-t}\big(R(a)+R(b)\big).
$$

The increase in log partition lies between the extreme logit changes. Hence this range bounds every token's excess NLL on that input. Set $t=\min(0.30,0.24/(0.24+R(a)+R(b)))$, leaving numerical headroom. This guarantee concerns a newly computed intervention on its own input. It need not hold if a different input receives that displacement unchanged. We test the latter separately.

## Contrast policy

Use the continuous weights $w=\operatorname{softmax}(L(r))$ over the complete frozen vocabulary. No token ID is extracted to steer generation. Define $u=a-\langle w,a\rangle\mathbf{1}$ and $v=b-\langle w,b\rangle\mathbf{1}$. A smooth gap between the leading logit and the read-weighted mean is

$$
F(t)=\tfrac12\log\sum_j \exp(2(u_j+t v_j)),\qquad
F'(t)=\langle\operatorname{softmax}(2(u+tv)),v\rangle.
$$

Starting at zero, take five deterministic tangent updates adding $\max(F(t)-0.01,0)/\max(-F'(t),0.01)$ and clipping to $[10^{-5},0.30]$. The common RMS denominator cancels from token order. The temperature and smooth gap serve as a surrogate only. This procedure neither certifies a winner nor bounds NLL by 0.25. It bounds residual magnitude. The emitted sequence comes solely from the actual normalized Qwen vocabulary head on each newly computed residual. No output is selected from the probability reference.

The frozen Gram factor is shared static computation and uses 16,777,216 bytes at width 2,048 in fp32. The additional head projections, continuous full-vocabulary reductions, two triangular solves and lookahead have real cost. Batched offline timings do not establish a deployment speedup.
