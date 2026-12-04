# Predicting a successful intact residual

Let H denote the unit first-answer residual of intact Qwen on a marked history, conditional on generating the full correct content prefix. The conditioning restricts the population and can introduce selection bias. We ask about the predictable part of this reference. [Balestriero and LeCun](https://arxiv.org/html/2611.41696v1) motivate separating predictable structure from nuisance variation. [Ren et al.](https://arxiv.org/html/2611.35007v1) distinguish decodability from useful geometry in world models. Here the views are deterministic functions of related token streams. Neither multimodal independence assumptions nor findings about visual control give a guarantee for language generation.

For square-integrable H and Z-measurable f, write \(m=E[H\mid Z]\). The cross term vanishes since \(E[H-m\mid Z]=0\). Hence

\[
E\|H-f(Z)\|^2 = E\|H-m\|^2 + E\|m-f(Z)\|^2.
\]

Only the sum is directly estimated out of sample. On the finite empirical distribution group identical features by their fp32 hashes. For an equal-feature cell C with unit reference Gram matrix K the within-cell sum is \(\operatorname{tr} K - \sum_{ij}K_{ij}/|C|\). Divide the sum over cells by eligible rows. The remaining error describes distance from those sample means. Singleton cells have zero within-cell error by construction. Sparse exact matches cannot identify a population noise floor, prove absence of information or attribute every error to the fitted map. Error summaries use equally weighted context means for inference. The empirical decomposition uses equal row mass to make the identity exact.

## Fit and interventions

Set \(x=h/\|h\|,\ u=r/\|r\|,\ v=C^{-1}r/\|C^{-1}r\|\), with reset residual h and current numerical read r. C is the v3.2 covariance of frozen RMS-scaled vocabulary rows plus 0.15 times its mean diagonal on the identity. Use Cholesky solves. Define \(Z=[x,u,v]\). On n successful training references minimize

\[
\sum_i\|H_i-Z_i w\|^2 + .01n\|w-e_1\|^2 .
\]

Solve the 3 × 3 normal equations with \(\sum Z_i^\top Z_i+.01n I\) and right side \(\sum Z_i^\top H_i+.01n e_1\) in float64. The shuffled fit rotates sorted eligible triples by four, so no group supplies its own target (at most four rows per context, at least eight total). Publish sufficient statistics and coefficient triples. Native arithmetic uses float32. Compare held-out prediction MSE for the unconstrained fit and shuffle, reset, bank and preconditioned bank. Compare realized unit head-input residuals separately, using squared chord distance \(2-2\cos\theta\).

For \(f=Zw\) compare normalized \(f-x\) and normalized \(f-x(x^\top f)\). The latter is tangent to the unit sphere up to rounding. Use u for norms ≤1e−7 and as the raw control. At every valid read apply \(h'=h+t\|h\|d\) with unit d. Compute t as the minimum of the v3.2 [contrast rule](../influence-v3-2/MATH.md) applied separately along u and v, using the full head and five fixed steps on each, bounded between 1e−5 and 0.30. This makes the displacement magnitude independent of w on a common prefix. The matched raw and shuffled arms compute the same two radii. Contrast itself keeps its original v-only policy. The norm cap gives no pointwise probability protection after RMS normalization. The native head alone determines the next token. All methods use the same frozen interface for the numerical state. Signed stops remain in historical references.

## Preservation

The [offline mixture frontier](../influence-v3-2/FRONTIER.md) uses \(q\ge(1-\alpha)p\) coordinatewise and \(\alpha\le 1-\exp(-0.25)\). Its pointwise guarantee for every token does not apply to this intervention. The empirical gate instead bounds the upper bootstrap limit of mean paired excess token NLL on fixed prose under real forced exposure. Transplant each complete precomputed recall displacement unchanged. No target, intact residual, shuffled reference, recipient gate or answer selection enters this forced addition. A separate recalculation on prose is diagnostic. A good regression score or structural termination alone cannot establish a preservation or generation pass.
