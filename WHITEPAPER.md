# Interior Web Transformers: Sparse Packet Memory as a First-Class Substrate

**James Jackson**

November 2026 · Technical revision for human review

## Abstract

Can a frozen decoder use a persistent bank of vectors to recall a cue after its ordinary context resets? On a local Qwen3.6-35B-A3B checkpoint, an external classifier identified the cue from the frozen bank on **558 of 768** held-out streams (72.66%, uniform chance 3.125%). The task reused 32 cue identities and varied three distractors. On a separate 100-cue panel, Qwen's own vocabulary head recovered **1/100** with the correct bank, **1/100** with a swapped bank, **1/100** with untouched Qwen and **0/100** with six-block mean pooling. The paired interval for the correct-bank likelihood advantage includes zero. The classifier establishes that cue information was accessible to a fitted readout under these conditions. How much of it Qwen can use remains unresolved.

A fresh matched comparison addressed the difference in candidate sets and streams. All readers ranked the same 32 cue IDs on 100 new streams. The frozen external decoder recovered **69/100** with its own bank and **1/100** with the paired donor's bank. Qwen's native head recovered **5/100** in both conditions. The positive result concerns the explicitly queried external readout. [Matched-panel evidence](evidence/matched/RESULTS.md)

## 1. Two implementations

A **packet** is one vector in a persistent bank. In the local graft, **block** means a contiguous group of frozen Qwen layers, and **packet** means state in the learned interior. Training adjusts how the graft writes and reads. The packet contents themselves evolve by recurrence.

| Property | Public PyTorch toy | Local Qwen graft used for the measurements |
|---|---|---|
| Structure | Six parallel attention/FFN branches receive the same embeddings. A learned output head consumes their concatenation. | One sequential, 40-layer hybrid decoder of width 2,048. Six blocks have 7, 7, 7, 7, 6 and 6 layers. Each hook acts on the residual stream after a whole block, preserving the order of attention, Gated DeltaNet and MoE operations. |
| Write and read | Six branch summaries contribute to one update per forward pass. Defaults are 32 slots, top-4 and decay 0.95. Learned affine LayerNorm transforms deposits. | Five between-block splices. Each uses a causal prefix mean, sparse top-4 deposits into 64 slots, decay 0.9, and an attention read over all slots followed by a residual addition. Each deposited row is capped at unit Euclidean norm. |
| State and gradients | A single near-zero packet parameter is shared across the batch. Summaries average across time and examples. A detached in-place copy commits the updated bank. The optimizer includes all model parameters. | Each lane starts with its own copy of near-zero state. Each prefix reads and writes its bank through five splices. Only the final prefix's bank carries into the next chunk. The only trained parameters are the splice projections. |
| Interpretation | Self-attention is unmasked. Future tokens and other examples can influence a prediction through the branches and shared bank. The commit cuts the state gradient across calls. The toy's shifted-token loop cannot establish causal per-stream recall. | The local CPU implementation reads Q4_K_M GGUF weights and dequantizes them for PyTorch operations. Base weights and MoE routing parameters stay frozen. Residual additions can still change which experts a token activates. The ordinary attention cache and DeltaNet state reset between chunks in the recall test. |

The first local fit detached the committed bank during training. A second fit let **only the recall targets** also differentiate through the preceding chunk's packet writes, using the projection values that produced them. Credit stopped after that one chunk. Both fits used the same initialization, synthetic training stream, loss normalization and 24 AdamW updates. Sixteen updates carried delayed recall gradients and eight contained only distractor targets. The public toy source and training loop are available here. The local graft, fitted weights and bank arrays remain separate from this public score release. [Toy source](interior_web.py) · [Training loop](train.py) · [Numerical evidence](evidence/README.md)

## 2. What the recurrence proves

Take one packet row. Let $d_t$ denote its deposit **after** any capping, assume $\lVert d_t\rVert\le M$, and let $0\le\lambda<1$. Then

$$
p_t=\lambda p_{t-1}+(1-\lambda)d_t
=\lambda^t p_0+(1-\lambda)\sum_{i=1}^{t}\lambda^{t-i}d_i .
$$

The triangle inequality and the finite geometric sum give

$$
\lVert p_t\rVert
\le \lambda^t\lVert p_0\rVert+(1-\lambda^t)M
\le \max(\lVert p_0\rVert,M).
$$

This bound holds even when deposits depend on the state, provided the deposit bound holds at each step. The local row cap supplies $M=1$. For a bank of $P$ rows, the deposit matrix has Frobenius norm at most $\sqrt{P}M$, so the same argument bounds the whole bank in that norm. The toy's learned affine LayerNorm has a scale and bias, and its optimizer also includes the bank. Applying the local unit bound to the toy's training trajectory would require additional assumptions.

An isolated write contributes $(1-\lambda)d_i$ when it arrives. **Holding future deposits fixed**, its vector contribution after $n$ more updates is $(1-\lambda)\lambda^n d_i$. Its norm retains a fraction $\lambda^n$ of its initial norm. Its squared norm retains $\lambda^{2n}$. The squared norm of the *whole* bank also contains cross terms between contributions.

| Subsequent updates at $\lambda=0.9$ | Isolated amplitude remaining | Isolated squared norm remaining |
|---:|---:|---:|
| 1 | 90.00% | 81.00% |
| 5 | 59.05% | 34.87% |
| 10 | 34.87% | 12.16% |
| 15 | 20.59% | 4.24% |

Five subsequent splice updates span one further complete Qwen chunk along a committed prefix path. A splice update and an input token are different units. Positive scalar decay preserves the direction of an isolated contribution. The numerical table can be regenerated directly. [Decay calculation](simulate_decay.py)

**Boundedness alone cannot establish correct recall.** From zero, the admissible deposits $(v,-\lambda v)$ leave the same final packet as $(0,0)$ for any nonzero $v$ of norm at most $M$. A decoder observing only that final packet cannot distinguish the histories. Nor does the recurrence prove contraction between two closed-loop trajectories. Their difference includes $(1-\lambda)(d_t-d'_t)$, because intervening reads can change subsequent writes. For example, a state-dependent deposit with Lipschitz constant $L$ under identical inputs gives the sufficient factor $\lambda+(1-\lambda)L$, strictly below one when $L<1$. Such a constant was not established for this graft.

Slot count, sparsity and gradient choice are design parameters. A rank-$R$ linear representation restricted to the span of the slot vectors needs at least $R$ spanning vectors. That observation supplies no general cue-count or recall guarantee. The local straight-through softmax estimator (temperature 5) trains a hard top-k writer. The boundedness argument requires neither that estimator nor a particular temperature.

## 3. Native Qwen recall

Each of 50 pairs used two different cues and identical distractors within the pair. The first chunk contained the cue and three distractors. After the ordinary context reset, a fourth distractor served as the query for the next cue token. Each condition scored the same target using the frozen full-vocabulary head. The swapped condition exchanged the two stored banks within that pair. Untouched Qwen received the same query and reset. Mean pooling averaged the six unmodified block endpoint tensors position by position before the frozen final normalization and head. The reset matters when comparing these scores to ordinary full-context inference.

| Inference condition | Detached fit, hits / 100 | Detached cue NLL | Prior-write gradient fit, hits / 100 | Prior-write gradient cue NLL |
|---|---:|---:|---:|---:|
| Correct bank | 1 | 7.0020 | 1 | 6.9180 |
| Swapped bank | 1 | 6.9946 | 1 | 6.9411 |
| Untouched Qwen | 1 | 8.5411 | 1 | 8.5411 |
| Six-block mean pooling | 0 | 16.6360 | 0 | 16.6360 |

NLL is negative log-likelihood in nats per target cue. Smaller is better. The paired contrast is **swapped minus correct**, so a positive value favors the cue's own bank. It was **−0.00734** before the gradient change (95% interval −0.01991 to +0.00417) and **+0.02307** afterwards (−0.00442 to +0.05845). The change in the contrast was +0.03041 (−0.00073 to +0.07036). These percentile intervals resample whole pairs, keeping both cues together. Both web conditions had lower mean cue NLL after retraining. The data leave the cue-specific advantage inconclusive. The three conditions with one exact hit recovered the same cue. Both fits used this same panel, so they do not constitute independent replications. [Trial scores, fit settings and replay](evidence/README.md)

The native evaluator uses negative natural-log target probabilities. Subtracting correct-bank NLL from swapped-bank NLL gives $\ln(p_{\rm correct}/p_{\rm swapped})$ for each cue. Exponentiating the mean paired contrast from the prior-write gradient fit gives a geometric mean target-probability ratio of **1.02333** (paired 95% interval **0.99559 to 1.06019**). Exponentiating the four-decimal NLL values instead yields 1.02337 (0.99561 to 1.06024). Both intervals include one. [Precision and pairing checks](evidence/MATH_AUDIT.md#native-target-probability-ratio)

## 4. Decoding the frozen bank

A separate experiment froze the second fit, reset the bank per stream, and recorded its $64\times2048$ values after one cue and **three distractors**, before any recall query. An affine ridge classifier was fitted to flattened banks. Centering and regularization used the training data. Each of 24 training distractor triples occurred with all 32 cue classes, as did each of 24 held-out triples. Training distractor IDs were even and held-out IDs odd in the range 32–63. The same cue IDs 0–31 appeared in both splits. The extractor excluded triples used in earlier web training and recall evaluation.

| Classifier readout | Correct | Accuracy |
|---|---:|---:|
| Training banks | 687 / 768 | 89.45% |
| Held-out banks | 558 / 768 | 72.66% |
| Uniform 32-way chance | 24 / 768 expected | 3.125% |

The context-clustered 95% interval was **67.84% to 76.82%**, resampling the 24 held-out triples and keeping each triple's 32 predictions together. In **20,000 within-context label shuffles**, none reached 558 hits. The largest count was 45 (one-sided plus-one estimate $1/20001$). This supports decodability across the sampled distractors for these familiar cue classes. An untrained writer, a probe on frozen residual features, new cue identities, longer streams and natural text were outside this comparison. The probe and native head had different output spaces and different test streams. Their two accuracy percentages cannot locate a failure in a particular read projection or establish a gain caused by training the writer. [Frozen-bank predictions and controls](evidence/README.md)

For a uniformly sampled archived row, cue entropy is 5 bits. Each class appears 24 times. With 210 errors in 768 predictions, Fano's inequality gives the empirical cue–prediction mutual-information lower bound $5-h_2(210/768)-(210/768)\log_2(31)$, approximately **2.79898 bits per cue**. The fixed probe sees only the bank, so data processing gives the same lower bound for cue–bank mutual information on this finite panel. This plug-in calculation supplies no population confidence bound. [Archive checks and derivation](evidence/MATH_AUDIT.md#empirical-fano-bound) · [Fano's inequality](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/b208f091f76052d60eda895dc8d13e97_MIT6_441S16_chapter_5.pdf#page=4)

### Fresh comparison on identical streams

We froze the checkpoint, prior-write-gradient adapter and external ridge decoder. The new panel used 50 pairs. Each pair shared a previously unused history distractor triple and query token, and carried two different cues. The 32 familiar cue IDs occurred three or four times each. The task schedule specified when to answer. The external reader had access only to the committed pre-query bank. All 32-way predictions used the same candidate IDs and tie rule. The four native arms also produced ordinary full-vocabulary winners under the chunk reset. The manifest, scoring rules and success criteria were committed locally before scoring. [Protocol](evidence/matched/PROTOCOL.md) · [Input checks](evidence/matched/inputs-receipt.json)

| Frozen condition | 32-way hits / 100 | Full-vocabulary hits / 100 |
|---|---:|---:|
| Native head, own bank | 5 | 2 |
| Native head, swapped bank | 5 | 2 |
| Untouched Qwen | 3 | 2 |
| Six-block mean pooling | 3 | 0 |
| External packet decoder, own bank | 69 | — |
| External packet decoder, swapped bank | 1 | — |

The **primary comparison**, native own minus swapped 32-way accuracy, was **0 percentage points**. Swapping changed ten 32-way predictions, all from one wrong cue to another. Both conditions recovered the same five trials, so every observed twin pair had zero net difference in hits. Resampling these pairs gives the degenerate percentile interval [0, 0]. That interval describes the observed pairs and does not establish equivalence on new data.

The external readout met all its **prespecified secondary criteria**. Its own-bank accuracy was **69%** (whole-pair bootstrap 95% interval **60–78%**, uniform chance **3.125%**). Its paired advantage was **68 percentage points** over its swapped-bank control (95% interval **58–77**) and **64 percentage points** over the native own-bank head (95% interval **54–74**). All intervals used the same 100,000 whole-pair bootstrap draws. The swapped bank contained a different cue by design. The comparison demonstrates usable recall through the external decoder for this synthetic task. It does not identify how much writer training contributed, establish a native capability gain, or test ordinary full-context generation. [Predictions and score replay](evidence/matched/RESULTS.md)

## 5. Compute and relation to existing methods

Each local splice has an address map $D\to P$, a write-value map $D\to D$, a read-query map $D\to D$ and a read-output map $D\to D$. Five splices at $D=2048$, $P=64$ have $5(3D^2+DP)=63{,}569{,}920$ trainable weights. For batch size $B$ and chunk length $T$, dense projection and packet work scales as $O(BT(D^2+PD))$ per splice. This implementation materializes prefix banks of shape $B\times T\times P\times D$. Top-k limits the destinations of a write. Scoring and reads still span the slots. A matched time, memory and throughput benchmark is needed to estimate deployment overhead.

| Prior work | Mechanism and point of comparison |
|---|---|
| Recurrent Memory Transformer | Carries designated memory-token activations between segments. The local Qwen graft places its bank outside the token sequence and reads it at residual boundaries. [Bulatov et al.](https://arxiv.org/abs/2207.06881) |
| Compressive Transformer | Keeps recent activations and compresses older ones into a secondary memory for attention. The graft updates the same fixed slots at each splice. [Rae et al.](https://arxiv.org/abs/1911.05507) |
| Infini-attention | Combines masked local attention with long-term linear attention to a compressive memory within an attention block. The graft leaves the backbone attention modules intact and adds separate reads and writes. [Munkhdalai et al.](https://arxiv.org/abs/2404.07143) |
| Neural Turing Machines | Address an external matrix with learned read and erase/add write heads. The local bank uses global decay and sparse additive deposits. [Graves et al.](https://arxiv.org/abs/1410.5401) |
| Memorizing Transformers | Retrieve stored key/value pairs by approximate nearest-neighbor lookup. Here top-k selects write destinations, and the query reads across all slots. [Wu et al.](https://arxiv.org/abs/2203.08913) |

These comparisons describe design choices. No head-to-head evaluation of these methods was conducted. The evidence supports neither a priority claim nor a capability improvement.

## Study status and provenance

This revision combines the earlier archive audit with one human-approved, inference-only evaluation on fresh synthetic streams. The checkpoint, adapter and external classifier were frozen throughout that pass. Short streams, a fixed cue vocabulary, explicit recall timing and a single fitted readout of each kind limit the findings. A human review checkpoint precedes any further cycle. [Study record](STUDY_REVIEW.md) · [Earlier evidence](evidence/README.md) · [Fresh evidence](evidence/matched/RESULTS.md)

The original paper records James Jackson's account that a remote-viewing session inspired the six-boundary geometry. That account documents the author's design history. The measurements above come from the synthetic experiments. This technical revision and evidence audit were prepared with AI assistance. [Original paper](https://github.com/jacksonjp0311-gif/interior-web-transformer/blob/c98192c45fce11d4e1b6ab2a745c402e52a9e389/WHITEPAPER.md)
