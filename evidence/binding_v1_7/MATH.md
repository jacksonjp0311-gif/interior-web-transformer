# Crossed binding and the historical audit

## A matched mathematical control

Let $K$ contain unit key vectors $k_1,k_2$ in slot coordinates and let $v_a,v_b$ be value vectors. An ideal additive bank storing assignment A has $B_A=k_1v_a^\top+k_2v_b^\top$. Exchanging the assignments gives $B_C=k_1v_b^\top+k_2v_a^\top$, hence

$$
B_A-B_C=(k_1-k_2)(v_a-v_b)^\top,\qquad
(B_A-B_C)^\top k_1=(1-k_1^\top k_2)(v_a-v_b).
$$

The sign reverses for query $k_2$. Identical addresses make the contrast zero and orthogonal addresses return the entire value difference in either orientation. A second mathematical control updates the addressed prediction error $e=v-B^\top k$ through $B'=B+\beta k e^\top$, $0\le\beta\le1$. For unit $k$ the new error at $k$ is $(1-\beta)e$. For any unit $j$, the read at $j$ changes by $\beta(j^\top k)e$. These identities hold before sparsity, gating, caps or numerical rounding. For example radial clipping after the update can change even an orthogonal read if it rescales a slot shared by both addresses. The synthetic fixtures cover orthogonal, overlapping and identical addresses. The real frozen historical path uses its actual sparse capped writes and dense read attention. [Audit code](audit17.py)

The analytic controls use the historical bank's slot and value widths. Normalize actual frozen input word embeddings for values and candidates. The two privileged orthogonal addresses occupy the first two slot directions. A second control draws two unit Gaussian directions per context, deterministically seeded, and uses the same two directions for lookup. A third draws two additional independent query directions. Random control seed is 170308 plus 100 times the panel number (A=1, B=2) plus the zero-based sorted context index. These controls receive the true identities and true key-to-value alignment; their results describe the specified ideal address geometry. Actual candidate scores are dot products of the unnormalized retrieved vector with normalized candidate word vectors. For address row matrices $R,K$, assignment-ordered value row matrix $V$, and normalized candidate embedding matrix $E$, all scores equal $(RK^\top)(VE^\top)$. Releasing $EE^\top$ and the relevant query-to-write Grams permits independent reconstruction of the controls without distributing any embedding vectors or model weights.

## Crossed endpoint

For query $q$, define $m(B,q)=s(a|B,q)-s(b|B,q)$. Native score differences are logit differences, equal to next-token log-probability differences on the same forward. In a context with A and reciprocal C, the signed binding interaction is

$$
D=\{m(B_A,q_1)-m(B_C,q_1)-m(B_A,q_2)+m(B_C,q_2)\}/4.
$$

Adding any bank-only or query-only score preference to $m$ leaves $D$ unchanged. Marginal answer frequency, a bag shared by A and C, and an ordinary query with no cue-specific history cannot establish this interaction. Natural bank/query interactions unrelated to the intended association can still produce a sample effect. Report context-level values, two-choice accuracy (ties score half), 32-way recall, and paired own-minus-control contrasts. The native head also supplies the unrestricted winner and full-vocabulary natural-log loss, using the actual log partition. Changed-value controls replace $a$ with $c$ at key 1 or $b$ with $d$ at key 2 while the other fact is held fixed. For $p=s(\mathrm{new})-s(\mathrm{old})$, report $p_{\rm changed}-p_A$ at the addressed and collateral queries separately. Count reversals of a previously correct collateral 32-way answer with the original-correct denominator explicit. Compare A with its reversed storage order at the same query.

## Frozen observations

The historical first and second fact chunks each start with fresh ordinary Qwen context. Only the per-stream packet bank carries between chunks. Both questions start separately from the same completed bank with fresh ordinary context. The inherited frozen model runs every original layer. Captures use the causal final prefix of each actual splice. For all five splices, retain the input to the write-address projection, dense address logits, sparse top-k probabilities, dense value output, final-prefix capped deposit, committed bank, and the queried mixture, output projection and post-addition residual. Check the real $0.9P+0.1d$ update against the hooked commit, and the attention-weighted mixture against the observed input to the projection. Only the final-position language-model head is evaluated after the whole sequence has completed its sequence-mixing layers.

The writer-side feature concatenates the two chronological write snapshots, except the commit feature which uses the second event's resulting bank at the named splice. A writer trace therefore supplies intermediate observations unavailable to an ordinary decoder of the final bank. Deposit and commit features retain every slot but select 64 deterministic value coordinates without replacement (CPU Torch seed 170307), bounded by the value width in fixtures. All other stage vectors use their full width. Separately report exact unsketched fifth-commit bank norm and distance to the A bank. A zero distance by itself carries no class-specific direction; a nonzero distance can arise for reasons unrelated to key binding.

For each enrolled context/form/site, reorder the two measured sparse write distributions by semantic storage key only for geometry reporting; retain ordinary chronological order for the probe. Record their full $2\times2$ normalized Gram, signed and absolute coherence, and entropy effective rank $\exp(-\sum_i p_i\log p_i)$ with eigenvalues normalized to sum to one. Do the same for the two dense read distributions, and record the complete query-to-write Gram. The two write addresses came from separate authentic fact chunks and may also encode order or context.

## External readers, baselines and uncertainty

Train a separate dual ridge reader for each stage on the four **training** contexts, five forms (A, C, change1, change2 and reverse) and both questions, giving 40 observations. The target is the normalized frozen input embedding of the answer token. Candidate embeddings at evaluation use the same frozen vocabulary table. Test identities receive no labeled enrollment. The external diagnostic still receives a 32-word candidate list, and a ridge prediction lies in the span of the training target vectors. A weak result on disjoint words may therefore reflect the measurement's lexical extrapolation. No external readout affects a packet state, injection or language model decision.

For each stage center the feature at its training mean and normalize it to unit length with the standard small-norm floor. The query direction is the normalized mean of fixed lexical embeddings for the ordinary question tokens. For independently normalized feature/query observations, the fixed kernel is

$$
k((x,q),(x',q'))=(x^\top x')\{1+q^\top q'\}/2.
$$

Fit training dual coefficients $(K+0.1I)^{-1}(Y-\bar Y)$. Add $\bar Y$ at evaluation, normalize the predicted direction, then score candidate word embeddings by cosine. The identical ridge treatment applies to query-only and order-only baselines. Query-only supplies the question vector as its feature. Order-only adds the binary position of the queried key in the recipient's history and receives no value identity. The bag ceiling receives both actual value identities and scores their mean embedding. The label-informed ideal controls and the bag can have high ordinary accuracy even when their interaction is uninformative.

For each A/C case, the reciprocal-swapped arm uses the other bank with exactly the same question. The zero arm uses an actual query forward with a literal zero incoming bank; storage trace features are zeroed. For A and C, a shuffled-bank control uses the same-form bank from the next sorted context modulo four on the unchanged recipient question. For an edited form, the comparator is its matched A bank. Reverse order uses C as its donor. Candidate-label shuffling also preserves all scores: compare the measured own $D$ with 256 random permutations of the 32 candidate columns, NumPy PCG64 seed 170309, shared across all readers and both replications. Archive exact native winners and candidate scores plus raw external scores for every arm.

Four independent contexts per replication yield $4^4=256$ ordered whole-context bootstrap resamples. All forms, queries, technologies and arms remain paired. Report percentile endpoints at 2.5% and 97.5%; these conditional pointwise intervals have coarse resolution. The diagnostic criterion requires in each replication positive lower endpoint of $D$, correct-bank two-choice accuracy at least 65%, and a gain over reciprocal swap of at least 10 percentage points with positive paired lower endpoint. Apply this criterion independently to each stage; it is an external discrimination test and cannot qualify native repair. The native qualification and intact-competence tests use the separate protocol. Preserve every stage and control when the criterion fails. The first stage missing the criterion identifies a limit of the corresponding measurement. A claim of irreversible information loss requires stronger evidence. [Native and developmental protocol](PROTOCOL.md) · [Offline verification](verify17.py)

To replay a completed historical-audit archive from the repository root, use a fresh destination for the receipt.

~~~sh
python -B evidence/binding_v1_7/verify17.py --archive path/to/audit --out fresh-audit-verification.json
~~~
