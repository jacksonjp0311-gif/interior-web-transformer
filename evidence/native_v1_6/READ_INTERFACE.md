# Phase B · Native read interfaces

The development experiment compares three projections at the first query splice. It leaves the stored bank, frozen writer, query-time write, read attention, all five original splices and Qwen weights intact. Qwen's ordinary final normalization and full unembedding produce the scores. No recipient cue, candidate list or external decoder is available to the inference function. Native candidate-set hits are computed afterward from those same logits.

## Parameterization

Let the measured post-write read mixture be a column vector $m$ in 2,048 residual dimensions. The historical projection is $W_0m$. Two trained alternatives add the same rank-at-most-four correction $U\Theta V^\top m$. The identity alternative starts from $m$. The regularized projection alternative starts from $W_0m$. Both initialize $\Theta$ to a zero 4-by-4 matrix and regularize the correction. Each trained alternative has 16 scalar coefficients and two fixed four-direction bases. At the stated model width the two shared bases take 65,536 float32 bytes in total, and each coefficient matrix takes another 64 bytes. The original projection remains frozen even when a learned correction is added. [Native query implementation](adapter.py)

Only eight training twin contexts supply the bases. For each twin, take the difference of the actual first query read mixtures and the difference between the two untouched-Qwen layer-seven intact-minus-reset residuals. Take the four leading right singular vectors of each eight-row difference matrix independently to obtain the columns of $V$ and $U$. The basis signs are canonicalized by the largest-magnitude coordinate. A singular value at or below $10^{-8}$ of the largest value yields an inactive axis. The axes are uncentered within-twin differences. The output basis uses privileged ordinary history only during development. Native inference computes the correction from the actual mixture alone. Singular values, active ranks and candidate hashes are published. The learned models use the same initial axes and examples.

The correction applies only to the first boundary at the final query position. On multi-token development language prompts, earlier positions retain the historical read projection. The intervened first splice produces its ordinary post-write bank. Later splices follow the original frozen rules and can respond to the modified residual. Both stored histories and intervening delay chunks use the unmodified historical graft.

## Bounded development objective

The train split has eight reciprocal twin contexts and 16 labeled lanes. Training uses one fixed pass in manifest order, two contexts per update and four updates per trained alternative. Selection uses a separate eight-context, 16-lane split. Split-local context numbers may repeat. The code checks actual histories with the differing cue replaced by a placeholder, query tokens, and sets of target IDs for overlap. The holdout is not an argument to the training function. Four short, separately supplied authored sentence prefixes each appear in one training round. The teacher uses the whole ordinary prefix through the frozen base with no packet graft. The student starts that prefix with a zero incoming bank and runs the frozen packet graft with its candidate first-boundary read at the final position. Scores are evaluated over the full native vocabulary.

For a lane with target $a$ and its twin's cue $b$, let $M=\tfrac12[(z_a-z_b)_\mathrm{own}-(z_a-z_b)_\mathrm{donor}]$. Both twins have the identical singleton query with ordinary context reset, so the other's own forward supplies the swapped logits. The scalar loss on the four training lanes is

$$
\overline{\mathrm{CE}_{\rm full}}+
0.25\,\overline{\mathrm{softplus}(1-M)}+
0.5\,D_{\mathrm{KL}}(p_{\rm base}\Vert p_{\rm student})+
0.005\lVert\Theta\rVert_F^2.
$$

The sentence KL uses natural logarithms over every vocabulary token. The program measures actual counterfactual native losses for both signs of one fixed-seed Rademacher matrix $\Delta$ per round, shared across alternatives. The two-sided SPSA estimate is $\Delta[L(\Theta+0.125\Delta)-L(\Theta-0.125\Delta)]/0.25$. This estimates a gradient from one direction, with finite-step bias and sampling variance. It requires no backward pass through the quantized suffix. Apply one Adam step with rate 0.15, moments 0.9 and 0.999, bias correction and denominator offset $10^{-6}$, then project onto $\lVert\Theta\rVert_F\leq2$. The Frobenius bound applies to saved states, while the two temporary probes can reach 2.5. Seed 160611 supplies the four perturbations. The Phase B wall budget is 690 seconds inside the supervised development worker. [Training and exact losses](train_read.py)

After the fourth update, freeze both coefficient matrices and save them privately with canonical tensor hashes. Score both frozen alternatives and the frozen original on the 16 selection lanes. Choose the lowest mean own-bank full-vocabulary cross-entropy. Exact ties prefer original, then the historical projection plus correction, then identity plus correction. Training examples, signed probe effects, component losses, all selection scores and every candidate's selection loss are retained. No sealed test result selects a coefficient, basis, step or candidate.

## Replay and interpretation

The development worker calls `train_select(base,web,train_rows,dev_rows,language_rows,outdir)` once. The function writes `phase_b_updates.jsonl`, `phase_b_training_scores.jsonl`, `phase_b_dev_predictions.jsonl` and `phase_b_selection.json`. Private files under `private/` allow `adapter.load_selected(selection_path)` to verify the selected tensor digest before qualification. The unmodified original is represented by `None`. A reader with the pinned local assets can regenerate the private tensors from the frozen seed, source and development manifest. Only numeric observations and hashes belong in the review package. [Tensor and leakage fixtures](test_train_read.py)

This experiment compares two specific low-rank parameterizations within four updates. A selection improvement concerns development full-vocabulary log loss. Only the independently sealed paired qualification can support a bank-dependent exact-recall claim. A failed result bounds this tested procedure and budget.
