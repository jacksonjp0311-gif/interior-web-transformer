# Mathematical audit of the archived cue predictions

The queue was empty, and the forwarding chat had completed. The previous bounded review verified a scalar recurrence, per-cue counts and paired NLL intervals. This update adds a standalone vector check and two transformations of the saved predictions. It used the decoder test rows, prior-write-gradient recall rows and pinned manifest from review commit `6ba33928f9fd1715f807ed70991205cff9a580e1`. The earlier checkpoint, fitted parameters, predictions and paper revision were preserved.

## Run the audit

From the root of this local review checkout, run the following commands. Both use only Python's standard library. The audit writes JSON to standard output. A standalone copy of the script also accepts `--evidence-dir` pointing to the directory containing the reviewed `manifest.json`, `decoder.jsonl` and `recall-crossgrad.jsonl`. It checks the manifest and both inputs against SHA-256 digests before calculating the results.

```sh
python -I -S -B evidence/archived_math.py
python -I -S -B -m unittest discover -s evidence -p test_archived_math.py -v
```

## Bounded packet norm

For the Euclidean norm, the one-step triangle inequality gives $\lVert p_t\rVert\le\lambda\lVert p_{t-1}\rVert+(1-\lambda)\lVert d_t\rVert$. If $0\le\lambda<1$ and each $\lVert d_t\rVert\le M$, iteration gives $\lVert p_t\rVert\le\lambda^t\lVert p_0\rVert+(1-\lambda^t)M$. The finite numerical tests exercise the implementation. The general argument follows from the nonnegative coefficients and the geometric sum. [Proof and recall counterexample](../WHITEPAPER.md#2-what-the-recurrence-proves)

For $p_0=(2,0)$, $\lambda=0.5$, $M=1$, the deposits $(1,0),(0,1),(-1,0)$ give the following trace. The cap applies to incoming deposits, so the initial norm may exceed one.

| Step | Actual norm | One-step triangle bound | Geometric bound |
|---:|---:|---:|---:|
| 1 | 1.500000 | 1.500000 | 1.500000 |
| 2 | 0.901388 | 1.250000 | 1.250000 |
| 3 | 0.279508 | 0.950694 | 1.125000 |

## Empirical Fano bound

Draw a row uniformly from the 768 archived held-out probe examples. Let $C$ be its cue, $B$ its frozen packet bank and $\hat C$ the fitted probe prediction. Each of the 32 cue classes occurs **24 times**, exactly once in each of 24 distinct distractor contexts. The empirical cue entropy is therefore 5 bits. The probe made 210 errors (558 hits), giving $e=210/768=0.2734375$.

The previous run's probe source scores each flattened bank with the same saved weights and bias. Its deterministic top-1 prediction depends only on that bank. Thus data processing and Fano's inequality give, under the empirical row distribution,

$$
 I_{\rm emp}(C;B)\ \ge\ I_{\rm emp}(C;\hat C)\
 \ge\ 5-h_2(e)-e\log_2(31).
$$

Here $h_2$ is binary entropy in bits. Its value is 0.8463541014, and the error-weighted term is 1.3546630536. The right-hand side is approximately **2.798982845 bits per cue**. This plug-in calculation gives a lower bound for the finite panel. A bound on population mutual information would require justified assumptions about the population cue prior and prediction error on new draws. No population confidence level is attached to this number. The native head used a different task and panel. [Fano’s inequality, Theorem 5.3](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/b208f091f76052d60eda895dc8d13e97_MIT6_441S16_chapter_5.pdf#page=4)

## Native target-probability ratio

The original evaluator used full-vocabulary cross-entropy for the same target ID in the two arms, giving negative natural-log probability in nats per cue. The archived contrast is **swapped minus correct**. For each target it equals $\ln(p_{\rm correct}/p_{\rm swapped})$. The script checks 50 complete, reciprocal donor pairs with two distinct cues and the same distractors within each pair. It computes each pair's mean log ratio and takes the mean across pairs. Each pair contains two cues, so this weights all 100 cues equally.

Exponentiating that mean gives a dimensionless **geometric mean of correct-bank to swapped-bank target probabilities**. The interval is the monotone transformation of the archived 95% percentile interval over whole twin pairs. This update reused its verified endpoints. It did not draw another bootstrap sample.

| Input precision | Mean NLL difference, nats per cue | Paired NLL interval | Probability ratio | Transformed interval |
|---|---:|---:|---:|---:|
| Full archived precision, shown rounded | +0.0230666031 | [−0.0044165779, +0.0584504106] | **1.02333** | **[0.99559, 1.06019]** |
| Round NLLs to four decimals before exponentiating | +0.0231 | [−0.0044, +0.0585] | 1.02337 | [0.99561, 1.06024] |

Both intervals include one. Exact native recall stayed at 1/100 for correct packets, 1/100 for swapped packets, 1/100 for untouched Qwen and 0/100 for mean pooling. The ratio measures probability assigned to the target. It does not resolve a cue-specific recall benefit.

## Verification record

**12 tests passed** under Python 3.12.10 with site packages disabled. The standalone command also completed successfully. The tests covered aligned and orthogonal vector updates, zero and invalid inputs, balanced classes within each context, invalid cue/prediction IDs, mixed or repeated distractor triples, Fano's perfect and chance limits, incomplete or broken donor pairs, invalid NLL, ratio direction on known probabilities, and the original archive's full-precision and rounded results. [Computation](archived_math.py) · [Tests](test_archived_math.py)

For provenance, the local native scorer (`evaluate.py`) and probe (`decode.py`) matched the source digests in the archived evaluation configuration and fit report. Their respective SHA-256 digests are `ca858effa59ecf33335b2817e1b2d49b5b181daf4bf8f3391256aebb0d8478f4` and `2f1031b055e930847e2175b2b4d87a07a0223c95444c72e08b3d6d7468cf943a`. The runnable audit works from saved decisions and NLL values. It performs no model loading, fitting or inference. A further cycle requires human review. [Study checkpoint](../STUDY_REVIEW.md)
