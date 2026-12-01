# Conditional directional Jacobian lens

The Anthropic reference implementation averages derivatives from source residuals to final residuals across prompts. Its estimator places a target-coordinate cotangent on every valid target position, sums the resulting downstream influence and averages over valid source positions. It fits one dense matrix per source layer. When applying the lens, it transports the source residual, then uses the model's final normalization and unembedding. Its ordinary lens omits the transport. The authors' generic corpus, pretrained lenses and interactive prompts are outside this study. We read the source at revision `581d398613e5602a5af361e1c34d3a92ea82ba8e`. [Estimator](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/fitting.py) · [Application](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/lens.py) · [Normalization and head](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/hf.py)

## Intervention and local coordinates

The frozen, 40-layer Q4 Qwen decoder has a 2,048-wide hybrid residual stream. This study uses the single-token query 100. A source is the actual residual immediately *after* the graft's read at splice 1, 3 or 5 (layer 7, 21 or 34 in one-based indexing). The observed injection is the output of the splice's read-output projection, including its direction and magnitude. The experiment checks the sum of that injection and the pre-read residual against the actual post-read residual. A diagnostic intervention adds its perturbation at this point and passes the outgoing packet bank through unchanged at that boundary. Subsequent attention, Gated DeltaNet, MoE routing and packet updates execute normally. [Local probe](transport.py)

Let $F_s(h,B)$ denote the actual later computation from that source residual $h$ and outgoing bank $B$ to the final residual $u$. Define

$$
z=N(u)=u\odot g /\sqrt{\operatorname{mean}(u^2)+\epsilon_{\rm rms}},
\qquad \ell=W_U z .
$$

Here $g$, $\epsilon_{\rm rms}$ and $W_U$ are the effective learned RMS scale, epsilon and output matrix selected by the frozen GGUF loader. This decoder applies no logit softcap. The implementation reads the actual head in vocabulary shards, respecting the loader's head selection. An intermediate ordinary lens uses $W_U N(h_s)$. The directional lens estimates changes in $z$ itself, so its output is multiplied by $W_U$ exactly once with no second normalization. The native output is the model's own logit tensor. Both restricted and full-vocabulary winners are computed when the method defines vocabulary scores. [Code and numerical fixtures](test_transport.py)

## Fit before evaluation

For a zero incoming bank on the same query, cache the actual residual $h_{s,0}$ and final normalized state $z_0$. Fit separate maps for each source and input replication. The fit uses only the 128 source residuals from the first two reference contexts in the two domains within that replication. Rows of the fit matrix are $h_{s,i}-h_{s,0}$. Use its first four uncentered right singular directions, with each direction's largest-magnitude coordinate made positive. The transport consumes no class labels or target-logit outcomes. Reference data select a four-dimensional perturbation subspace. All class identities in the independent enrolled reader still have labeled examples.

For each source, at two prescribed centers (lowest familiar ID of the first prototype context and lowest unseen ID of the second), capture the natural post-read source state. For each unit basis direction $q_k$ and center $b$, set $\eta_b=0.01\max(1,\|h_{s,b}\|_2)$. Run equal positive and negative perturbations on the *same incoming bank* for that center. The downstream calculation includes the change of the final RMS normalization. Define

$$
t_k=\frac12\sum_{b=1}^2
\frac{(N\circ F_s)(h_{s,b}+\eta_b q_k,B_{s,b})
      -(N\circ F_s)(h_{s,b}-\eta_b q_k,B_{s,b})}{2\eta_b},
\qquad \widehat J_s=\sum_{k=1}^4 t_k q_k^\top.
$$

Thus $\Delta\hat\ell=W_U\widehat J_s\Delta h$. For an absolute lens prediction the anchor supplies $\hat\ell(h)=W_U[z_0+\widehat J_s(h-h_{s,0})]$. Calibration of derivatives at two centers and application at the zero anchor requires empirical validation. These finite steps can cross expert or packet selection boundaries. The estimator drops all perturbations orthogonal to the four fitted directions. The factor receipts record singular values, retained perturbation energy, step sizes, Frobenius norm, tensor shapes and digests. The arrays can be regenerated with the pinned local assets. No model parameter is fitted.

This conditional fixed-query estimate differs from Anthropic's generic corpus-averaged, multi-position dense residual-to-residual Jacobian. At width 2,048 a full dense float32 map for three sources alone contains 48 MiB of coefficients. Computing every derivative row would require 2,048 output-coordinate sensitivities at each calibration point. The bounded estimate uses 48 signed single-position lanes per replication, batched in one model forward. Its three pairs of float64 factors occupy 384 KiB per replication. The actual benchmark's guarded wall time and working set cover more than factor storage.

## Counterfactual validation

Hold the third reference context out of basis and derivative fitting. In each domain and replication use its first four ascending identities for validation. Evaluate the fixed estimator again on every sealed stream. For the observed natural residual difference $\Delta h=h_{s,\rm own}-h_{s,0}$, make two different comparisons.

1. Run a zero-bank query and add $\Delta h$ at source $s$. Compare its 32 candidate logits to those of an unperturbed zero-bank lane in the same batch. This is the controlled, downstream effect of changing the residual at that one point. The outgoing bank of the intervention site stays on its zero-incoming trajectory.
2. Compare the natural own-bank output with the zero-bank output, both unmodified. This includes every bank-dependent path, including later reads of the carried state. Differences from the residual-only effect may combine bank effects, altered later computation and nonlinear interactions.

Archive per-lane candidate vectors for the prediction and both measured contrasts. The fidelity statistic $\sqrt{\sum_i\|\widehat{\Delta\ell}_i-\Delta\ell_i\|^2/\sum_i\|\Delta\ell_i\|^2}$ uses raw candidate-logit differences. A predictor of zero has relative error one when the denominator is positive. A vector cosine describes alignment, and target-minus-foil margins separately measure cue discrimination. A common shift of candidate logits can affect fidelity while leaving their ranks unchanged. The preregistered fidelity thresholds determine which claims about the fitted transport may be interpreted. The validation is candidate-scoped although the lens also returns unrestricted vocabulary winners. A poor approximation leaves the conditional transport measurement unresolved. [Preregistered thresholds](PROTOCOL.md)
