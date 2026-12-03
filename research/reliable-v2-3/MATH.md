# A positive margin in the frozen vocabulary

The requested margin is one logit above the strongest of **all** vocabulary rivals at a single answer position. All four widths use the same frozen read at that position. A target-aware search supplies a test of reachability on training and monitoring data. The deployed controller receives only the bank and current query.

## Native RMS and the cone

Let $H$ be the residual width, $h$ the reset residual, $B$ the ordered basis, and $z=h+Bc$. The frozen bias-free head gives token $j$ logit $w_j^T D z/\rho(z)$, with diagonal final RMS weight $D$ and $\rho(z)=\sqrt{\|z\|^2/H+\epsilon}$. Form $P=W D[h,B]/\rho(h)$ from cached native fp32 head rows in fp64. For target $y$, set $(b_j,g_j)=P_y-P_j$. Every rival must satisfy

$$
 b_j + g_j^T c \ \ge\ \kappa\,\|F[1;c]\|_2, \qquad \kappa=1 .
$$

The first rows of $F$ are the QR factor of $[h,B]/\sqrt{\|h\|^2+H\epsilon}$. An extra row is $(\sqrt{H\epsilon}/\sqrt{\|h\|^2+H\epsilon},0,\ldots,0)$. Thus the norm equals $\rho(z)/\rho(h)$, including when columns are dependent or the residual is zero. A second QR factor $Q$ of $B/\|h\|$ gives the displacement constraint $\|Qc\|\le4$. Each coefficient lies in $[-8,8]$.

Near cancellation can amplify numerical error or reward almost complete removal of the query. For this diagnostic we additionally impose $h^Tz/\|h\|^2=1+(h^TB/\|h\|^2)c\ge0.05$. Cauchy–Schwarz gives $\|z\|\ge0.05\|h\|$. This halfspace excludes some well-conditioned solutions and limits conclusions about insufficient directions.

## Finite search and independent checks

The bounded search uses the first eight independent training groups and the first eight monitoring groups. Each group has crossed assignments and two queries per assignment for each source seed, 201 and 202. It tries 4, 8, 16 and 32 ordered directions for every group member. The retained prefix solution warms the next width. Group order alternates which split and seed go first. The maximum geometry wall time is 3,600 seconds within the development supervisor.

At each step the search scans the entire vocabulary and adds up to twelve worst rivals to its constraint set. SLSQP minimizes a nonnegative additive slack plus $10^{-7}\|c\|^2$ against buffered cone constraints with analytic derivatives. Its inner iteration limit is 80. At most twelve rival-set expansions are solved per width. The numerical goal is 1.005 logits. A proposed witness is checked in the full projected vector and again in the original runtime at the rounded fp32 residual. Published positive results require both native and projected margins at least 1, identical target winners, maximum absolute logit error at most 0.001, the physical and trust bounds and successful ordinary-vs-cached reset parity. Exact zero or negative search outcomes are unresolved. The study issues no global impossibility certificates.

A training region retains the cut rival IDs, affine rows, both norm factors and trust coefficients. They define a relaxation of the full-vocabulary feasible set. The auxiliary training loss is zero on the retained cuts whenever they are all satisfied. The original full-vocabulary objective remains active. A native-validated coefficient vector attests to existence within each retained region. Monitoring labels, oracle coefficients and token IDs never enter the deployed reader.

Each query publishes its worst rival, numeric difference row, coefficient vector, projected and actual native scores, displacement and alignment. For the first monitoring query in each seed the archive additionally contains complete projected and native score vectors at every width, all four base coordinate columns plus the intercept, and the two norm factors. Offline replay independently rescans these examples and recomputes each remaining recorded worst-rival margin. Wider all-vocabulary basis matrices on the other queries require local forward reproduction. Same-question headroom reflects privileged native margins on a small development set. Paired controller predictions assess how much of that observed headroom a label-free readout reaches.
