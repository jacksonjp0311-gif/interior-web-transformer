# What the retention interventions measure

A stream begins with the original frozen packet seed and acquires its first cue with all five original splices. It then acquires a different key and cue in a second chunk. The two keys are queried separately, each starting with an empty ordinary context and the same saved bank. Query effects do not carry from one fact to the other. Each native prediction uses the actual checkpoint through the final norm and vocabulary head. For long sequences the runner selects the final hidden position after the final decoder block, then applies the model's positionwise normalization and vocabulary projection. The qualification receipt records the maximum absolute difference from a full-output intact reference forward. [Closed-loop runner](qualify.py)

## Update and bound

Let \(p_{i,s}\) be a slot vector before splice \(i\), and \(d_{i,s}\) its observed capped proposal. The original writer uses \(g=0.1\) at every slot, including slots with zero proposal. The gated writer uses \(g=0\) for zero proposals. Otherwise \(g=0.1\min(1,\max(0,1-\cos(p,d)))\). Cosine uses an epsilon of \(10^{-12}\) for each input norm. A zero incoming slot thus receives the full 0.1 blend for a nonzero proposal. Both policies commit \(p'=(1-g)p+gd\). Every slot bounds \(0\le g\le0.1\), \(\|d\|_2\le1\). With \(\rho_t=\prod_{i=1}^t(1-g_i)\), iteration of the triangle inequality gives

\[
\|p_t\|_2 \le \rho_t\|p_0\|_2 + (1-\rho_t).
\]

The numerical trace checks this bound for each live slot from its post-acquisition state. It also checks the actual original splice's ordinary proposal recurrence before any intervention, and verifies the resulting final bank against the five realized last-prefix proposals. At nonfinal positions within a gated chunk, the model reads the correspondingly gated prefix bank. This preserves the interaction between earlier residual injections and all downstream proposals. [Update implementation and checks](retention.py)

## Twin contrast and interference

For two matched streams, use \(\Delta x=x_a-x_b\) and \(\bar x=(x_a+x_b)/2\). Expansion of the two update rules gives the exact per-slot identity

\[
\Delta p'=(1-\bar g)\Delta p+\bar g\,\Delta d
                +\Delta g\,(\bar d-\bar p).
\]

The runner propagates three signed vectors from the immediate, post-second-acquisition bank. The first starts at the measured twin contrast. The next two start at zero and receive, respectively, the differential deposit and differential gate terms. Each step multiplies all prior terms by \(1-\bar g\). The archive records each component norm and the maximum coordinate error of their signed sum. Their norms need not add. For each carried bank \(P\), the absolute contribution \(\rho P_0\) also isolates the initial state in its realized sequence of gates. The common deposit component is the twin midpoint of \(P-\rho P_0\). Group-level distances use the Frobenius norm across all slots and coordinates. A zero vector has no direction; an indicator identifies cosine placeholders in the archive.

Holding all future deposits equal between twins and using the ordinary common coefficient gives \(\Delta P_t=0.9^t\Delta P_0\), with \(t=5k\) for \(k\) full chunks. The named common-ordinary fields compare that reference prediction with the actual tensor. A small raw difference at long delays can approach floating-point resolution. State-dependent proposals or gates add the other terms in the displayed identity. This calculation does not prove cue discrimination or identify a failure of binding either key.

## Fixed proposals and closed-loop evidence

Development measures a deliberately isolated calculation. Each distinct distractor chunk or second storage chunk is run through the ordinary frozen model starting from a literal zero bank. All five capped final-prefix proposals are recorded for that token tuple. Replaying those identical proposals into alternate carries separates the update algebra from feedback in the residual stream. The first storage chunk is always acquired normally. Four crossed banks per context carry the first and second cues as \(aa,ab,ba,bb\). The difference \(aa-ba\) varies the first cue with the second fixed; \(ab-bb\) does the same with the other choice of second cue. The first-fact main contrast averages these vectors. The second-fact main contrast averages \(aa-ab\) and \(ba-bb\). The signed interaction is \(aa-ab-ba+bb\). Both main contrasts sum to the diagonal \(aa-bb\). The development rows record their norms, the four simple-effect norms, and the reconstruction error. Paired bank separation need not yield usable keyed recall.

Qualification instead runs ordinary and gated states through their own actual five-site trajectories. Matched 48-lane calls share the frozen model and the exogenous tokens. Bank and residual values remain local to each lane. At each delay endpoint the competing last chunk and the length-matched unrelated last chunk branch from the same pre-step state. Only the unrelated branch continues to the next endpoint. Frozen-before-second retains the first fact only; frozen-after-both holds the ordinary post-second-acquisition bank. Identical archived query predictions for those fixed states are reused. Both actual cues vary in a swapped-bank comparison. The true-cue-versus-other-fact logit contrasts and independently keyed queries quantify binding on these trials. This comparison alone cannot identify which original fact caused a particular bank displacement.

The raw rows preserve the randomized candidate order, both actual and twin-answer logits, the other fact's vocabulary logit, the full-vocabulary winner and log partition. The intact control covers all immediate trials and the first twin context in each replication for each delayed condition. Untouched query-only Qwen, a graft with its original packet seed, and a graft with a literal zero packet input are separate controls. Held-out language scoring uses the final true token after an intact prompt, after a suffix-only reset, and after carrying a prefix bank into that same suffix. [Preregistered thresholds](PROTOCOL.md) · [Synthetic tests](test_retention.py)
