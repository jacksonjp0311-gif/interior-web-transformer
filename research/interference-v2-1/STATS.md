# Native qualification and independent recount

Two independent panels contain 24 context groups each. Each group supplies two reciprocal assignments in a one-fact and a crossed two-fact task. Every stream starts from a fresh persistent state. Each query starts at native position zero. The two optimizer seeds see the same held-out groups. Report them separately. The 32 candidates define a diagnostic scoring space. The primary endpoint uses the entire frozen native vocabulary.

## Scoring

At a fixed recipient query, compare the correct matrix, its twin’s actual matrix, a fresh matrix and disabled memory. In ridge memory the fresh-state covariance is positive definite and the fitted value matrix is zero. Both twins use exactly the same query, so the opposite twin’s actual native forward supplies the donor logits. Rescore those logits against the recipient target. The independent replay checks equality of the partner’s native winner, partition and all candidate scores. When the fresh-state and disabled residuals are byte-identical, one native head call serves both. The archive records that equality.

For target $y$, native logits $z$ and strongest different token $j$, the full margin is $z_y-z_j$ and target NLL in nats is $\log\sum_i e^{z_i}-z_y$. Rank is one plus the number of tokens with a larger logit, plus equally scoring tokens with smaller native IDs. Full argmax and strongest alternative break ties by smallest native ID. A candidate tie uses the first occurrence in its preregistered candidate list. Record these two winners, the strongest rival ID and logit, native rank, log partition, and all candidate logits. Report group-paired differences and empirical 0th, 10th, 25th, 50th, 75th, 90th and 100th percentiles of the recipient’s ranks, NLLs and full margins. The raw records allow rival counts and other descriptive distributions.

For the crossed task, let $g_{aq}=z(v_0)-z(v_1)$ for recipient assignment $a$ and key $q$. The signed interaction per independent group is $(g_{00}-g_{10}-g_{01}+g_{11})/4$. Report the proportion of assignments where the correct bank answers **both** queried keys with the correct unrestricted IDs. Also report the stricter all-four rate per group and the joint correctness of both assignments at a fixed key. These are distinct events. The registered paired bank gains are differences of recipient unrestricted hits, with the same target, assignment and query.

## Frozen decision

Each training seed must satisfy every gate on each panel. At immediate read, unrestricted accuracy is at least 0.80 for both fact counts. The lower paired 95% bounds on correct-minus-swapped and correct-minus-zero accuracy must exceed zero. Crossed discrimination requires a positive lower bound on the signed interaction and a both-queries joint accuracy of at least 0.80.

After 2, 8 and 32 stores under unrelated and competing interference, score the same independent groups with each fact count. Require an absolute unrestricted accuracy of at least 0.65 and a lower bound of at least zero on the paired difference between delayed accuracy and 0.80 times immediate accuracy. Enforce bank specificity and crossed discrimination throughout. A fresh matrix and a matrix carried from two facts must each have an upper paired 95% bound on excess ordinary target NLL of at most 0.25 nats. Each panel has 32 different ordinary continuations. Report exact test scope before interpreting language preservation.

Compute pointwise percentile intervals from 10,000 whole-group bootstrap resamples with NumPy PCG64 seed 210901. Average reciprocal assignments and query lanes inside each context before resampling. For language, resample the 32 prompt-level paired NLL differences. All uncertainty is conditional on these synthetic cue pools, grammars and two fixed fits. The full decision is a conjunction of the preregistered gates, the true-reset checks, native frozen parameter check, retained bytes, time budget and completed controls. Keep a failed decision and dependent broader grammar/multitoken work at human review. Unobserved cells following a resource stop stay unobserved.

## Retention measurements

For each target write record its presentation step, the full trace of global cap factors, write strengths, local scales, absolute address–query overlaps, and the absolute overlap of each later write with the target's write key. For globally capped additive writes, the isolated coefficient of an existing contribution is multiplied by the product of *subsequent* cap factors. Report this product and its log. The target's own cap and strength affect its initial contribution. Later value/key correlations, the read gate and competition from other vocabulary tokens can also affect answers. The selective and ridge challengers leave the global factor at a neutral one; their rows carry an explicit applicability flag. Compute the prebridge vector norm and its cosine with the stored native lexical anchor. These are descriptive geometry measurements conditional on the chosen interface. For ridge record each update denominator, final covariance eigenvalue extrema, asymmetry and state norm. The native candidate and comparator gates use actual outputs. A low prebridge measurement alone cannot establish information loss.

## Comparators and cost

The selected interface and both historical v2.0 seeds, exact v2.0 initializations, selected writer/readout before subsequent training, and its fresh-initializer counterpart see matched streams. Save paired selected-minus-comparator full accuracy, full margin and target NLL with uncertainty in every cell. A checkpoint warm start and an untrained random initialization answer different questions. Deterministic comparison paths may reuse a measurement only if the entire model configuration and tensor bytes match. The file records these aliases.

Compare intact history and the equal-byte token ring on the first four groups in each immediate cell and the first group in each delayed/interference cell, using the selected candidate's state allowance. The references have their own raw responses and wall-time receipts. They do not supply observations to the learned READ. Per-cell associative timings describe offline shared-chunk evaluation, including native scoring and diagnostics. Receipt counts and workstation totals accompany the scalar timings. A cached cell cannot establish single-stream deployment latency or a speed advantage.

Read the sealed compressed JSON Lines in `qualification.jsonl.gz`. Each trial identifies panel, fit, assignment, queried key, fact count, interference, delay and writer. The portable verifier requires Python 3.11+ and NumPy. From the repository root, use

```console
python -B research/interference-v2-1/verify21.py --archive research/interference-v2-1/results/seal --panels research/interference-v2-1/panels --output verification.json
python -B research/interference-v2-1/verify21.py --development --archive research/interference-v2-1/results/fit --panels research/interference-v2-1/panels --output development-verification.json
python -B -m unittest discover -s research/interference-v2-1 -p test_qualification21.py
```

Archived 32-way logits independently reproduce candidate answers and the four-cell interaction. The full-vocabulary winner, strongest rival, rank and log partition are forward-time receipts. Their mutual consistency, the reported strongest rival’s dominance over archived candidates, paired donor identity and resulting counts can be checked without local Qwen. Recomputing every rank against every vocabulary row requires the local Qwen files and a new forward pass.
