# Phase A — first-read projection geometry

To check a completed package from the repository root, point the verifier at the directory containing both `phase_a.json` and `geometry_predictions.jsonl`. It uses the historical archive, NumPy, and CPU PyTorch. It recomputes paired score estimates, permutations, global rank, restricted spectra from their Gram matrices, and scatter traces without invoking a language model.

```sh
python -B evidence/native_v1_6/phase_a.py --verify-dir path/to/geometry-output
```

Phase A replays the pinned v1.5 archive for both replications and freshly recomputes replication A on its original 64 keyed lanes. These are previously observed contexts. Their historic labels and outcomes are public. This reproduction and the diagnostic inverse reader establish no independent confirmation of a new system's native performance. Phase A imports neither the v1.6 development packet examples nor its final holdout. The only enrolled alphabets here are v1.5 familiar IDs 0–31 and its replication-A unseen IDs 65536–65567. All 32 identities in each alphabet receive independently generated labeled enrollment examples.

## Frozen source and controls

The SHA-256-pinned v1.5 manifest verifies eight predecessor artifacts before the new computation. Recount the 128 historical keyed rows by stage, bank arm, replication and domain. Freshly run the original 192 A reference histories in six 32-lane batches, reconstruct the original stage-specific readers, then run the original two 32-lane A evaluation batches. Each domain has two class-balanced prototype contexts and one separate context for calibration of score units. Enroll the normalized first deposit slot sum, normalized committed bank slot sum, normalized bank slot sum after the query write, weighted packet mixture $x$, and native linear read projection $y=W x$. The first four-token history ends before the singleton reset query 100. Reproduce the natural web suffix from the query and the untouched model on the full ordinary history ending in that same query. Geometry preserves correct, reciprocal donor and zero incoming bank controls. Each fresh prediction stores the relevant 32 scores, paired labels, actual vocabulary winners on the two natural paths, and receipts against v1.5.

The symmetric decomposition of own minus donor and own minus zero uses updated banks $B_1,B_0$ and dense attention vectors $\alpha_1,\alpha_0$. Content contributes $C=\bar\alpha(B_1-B_0)$ and routing contributes $R=(\alpha_1-\alpha_0)\bar B$, where bars denote pair averages. The two terms sum to the observed mixture difference. The same decomposition after the bias-free projection uses $WC,WR$. The computation checks coordinate closure against actual hooked outputs before saving the norms, cross-dots, and cue-independent geometric receipts. The release omits full packet, weight and hidden-state arrays. [Inherited derivation](../read_v1_5/MATH.md)

Fresh rank agreements compare all three conventional stage arms, all three native head arms and the intact baseline with their original winners. The direct natural native forward is compared with the archived direct zero-delay-equivalent frozen-bank query from the same batch size. Report the exact differences. Declare the numerical reproduction acceptable only if every tested winner agrees, all saved stage and native-candidate score differences are at most 0.001, and every compared decomposition scalar differs by at most $10^{-6}$.

## Spectrum, conditioning and class scatter

Use a float64 SVD of the actual frozen output map, $W=U\Sigma V^\top$. Record every singular value and matrix dimensions. Numerical rank counts $\sigma_i>10^{-8}\sigma_{\max}$. The energy effective rank is $\exp[-\sum_i p_i\log p_i]$, with $p_i=\sigma_i^2/\sum_j\sigma_j^2$. Report the full 2-norm condition number when the measured smallest singular value exceeds zero. An exact algebraic rank claim requires stronger evidence than a finite-precision spectrum.

Within each of the two prototype contexts remove its mean across the same 32 cues. Write the resulting class rows as $A_i,B_i$. Compute the between-class means $H_i=(A_i+B_i)/2$ and within-class deviations $E_i=(A_i-B_i)/2$. Release both $32\times32$ Gram matrices. The reported between and within scatter are respectively $\operatorname{tr}(HH^\top)/32$ and $\operatorname{tr}(EE^\top)/32$. These measurements concern variation after subtracting context means, with two examples per identity. They cannot estimate an unrestricted population covariance.

Construct $Q$ from the right singular vectors of the mixture-space class means $H_x$ above the same relative numerical rank cutoff. The singular values of $WQ$ describe gain on this independently enrolled cue span. Release the spectrum of $WQ$, its Gram matrix, the mixture/output class spectra, and each observed output class mean's cosine with the mapped mixture class mean. The leading right-singular overlap is $\|V_{1:32}^\top Q\|_F^2/\dim Q$. Report an analogous overlap between the enrolled output span and the leading left singular directions, and between the input cue span and the subspace retained by the inverse. These are descriptive overlaps of subspaces from this enrollment.

## Fixed reference-aligned inverse

Set $K=\{i: \sigma_i\ge10^{-3}\sigma_{\max}\}$ once before scoring. For observed projected row $y$, reconstruct

$$
\hat x=\mu_x+V_K\Sigma_K^{-1}U_K^\top(y-\mu_y).
$$

Here $\mu_x,\mu_y$ are the original two-context enrollment centers. Score $\hat x$ with the already calibrated mixture-space cosine reader. Separately report native projected-space scores using that space's own independently calibrated templates. Preserve the empirical norm of $\hat x-x$ and the norm of $x-\mu_x$ on each lane. The inverse never enters the frozen model's residual stream. A favorable result establishes accessibility under this readout on the previously observed panel. A failure leaves invertibility off the empirical span, sensitivity to truncation, and performance with other readers unresolved.

For each of the six readers and every arm, archive the whole 32-score vector. The deterministic cyclic-label control shifts the score columns by one. A further 256 random permutations of those columns (NumPy PCG64 seed 160503) preserve score values and use the same assignments across all controls, readers and both domains. Report their means, central 95% ranges and counts equaling or exceeding the measured statistic. These are descriptive label-permutation nulls conditional on this fixed design. No cutoff or reader may be changed after observing outcomes.

Compute symmetric two-choice margin, tie-half accuracy and 32-way accuracy by reciprocal twin. Within each domain resample the 16 whole contexts 20,000 times with paired draws (NumPy PCG64 seed 160501), preserving both lanes and every reader and control. Report pointwise percentile intervals for each arm, own-minus-swapped, own-minus-zero, ordinary mix-minus-projection, inverse-minus-projection and mix-minus-inverse. Different calibrated score spaces have different units. Cross-reader accuracy differences can be compared directly. The paired margin differences retain the units of their individually calibrated scores. The reported intervals are conditional on the frozen checkpoint, these enrolled classes, and the single A replication. B is represented by the archival recount only. The four-minute historical estimate is approximate. The phase checks its 400-second limit between sequential batches and the study supervisor enforces the global process budget.
