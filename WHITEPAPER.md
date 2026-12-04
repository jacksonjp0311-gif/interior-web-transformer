# Interior Web Transformers: Sparse Packet Memory as a First-Class Substrate

**James Paul Jackson**

December 2026 · Research package v3.3.0 · Technical revision

## v3.3 · Representation alignment and preservation

**HOLD at Stage 1.** The clearest failure occurs after the system retrieves a usable numerical value. At the same generated prefix and displacement magnitude, changing the read direction changed which token won at the frozen vocabulary head. The intervention that better matched intact-context geometry lost 880 complete answers against the raw direction. Both failed the forced-language criterion.

### Which representation should a memory read recover?

[Platonic Reasoning](https://arxiv.org/html/2611.41696v1) motivates asking which part of an intact representation is predictable from the available view. [The Content–Geometry Tradeoff in World Models](https://arxiv.org/html/2611.35007v1) motivates measuring how the geometry of a representation affects its use. We test a specific analogue in language generation. The assumptions and empirical results of those studies do not establish the behavior of this architecture.

Let $H$ be the unit final residual before the first answer token on intact histories where Qwen freely generated the complete stored content. Let $Z$ contain the reset residual direction, numerical read direction and its regularized head-covariance transform. For $m(Z)=E[H\mid Z]$ the cross term has conditional expectation zero, giving

$$
E\|H-f(Z)\|^2=E\|H-m(Z)\|^2+E\|m(Z)-f(Z)\|^2.
$$

We fitted three global ridge coefficients on 21 successful standardized histories across 11 training contexts. On 27 successful, independently held-out histories across 12 development contexts, the linear prediction had context-averaged squared error 0.5590 on seed 201 and 0.5589 on 202. Shuffling training references between contexts gave 0.5655 and 0.5653. Reset alone gave 0.7045. A separate literal format produced 13 eligible development examples. All 27 standardized joint feature vectors were distinct. The resulting zero empirical within-cell error is automatic. The population information limit remains unidentified.

The selected policy projected the linear prediction onto the tangent plane at the reset direction. It moved the unit head input about 0.006 closer in squared distance to the standardized intact reference than a raw-direction intervention at equal norm. Shuffled tangent was statistically indistinguishable on that metric. Yet on all 48 development queries per seed, tangent gave 45 exact answers, shuffled tangent gave four and three, and raw gave 48 each. The alternative direct difference gave zero on both seeds. The [selection receipt](research/alignment-v3-3/results/seal/selection.json) precedes fresh scoring. No held-out answers or intact vectors enter the native generator.

### What survives the reset?

We held the transformer, bank, writer, addresses, transaction logic and structural stopping rule fixed across the new direction comparisons. After two different histories the disabled query reproduced all fresh logits exactly. Every generated token came from the unrestricted frozen head. We tested 24 independent marked contexts in two panels, with two seeds on the same contexts, reciprocal histories, revisions and competing writes. New identities required a wider lexical filter. The observations below repeat contexts and cannot be treated as independent binomial samples.

| Reader | Exact /1,632 | Latest /672 | Unchanged /960 | Mean forced excess across strata, nats |
|---|---:|---:|---:|---:|
| Historical B_gate on shared stack | 1,632 | 672 | 960 | 66.113–76.455 |
| v3.0 | 1,030 | 374 | 656 | 0.819–3.016 |
| v3.2 contrast | 1,560 | 629 | 931 | 3.325–5.183 |
| Matched raw | 1,630 | 670 | 960 | 1.563–4.210 |
| Shuffled tangent | 140 | 29 | 111 | 0.307–1.560 |
| Selected tangent | 750 | 266 | 484 | 0.894–3.101 |

Across the four panel–seed strata the paired tangent-minus-raw exact differences ranged from −57.4 to −50.5 percentage points. Every 95% context-bootstrap interval excluded zero. All 882 first mistakes occurred on active reads with the correct raw bank argmax. At those very positions the matched raw direction produced the correct native token in every case. Two of its sequences failed later. This [paired comparison](research/alignment-v3-3/results/contrasts.json) identifies a direction-dependent expression failure on the tested paths. A separate full-occupancy singleton test also found one incorrect raw bank argmax. Storage cannot be assumed perfect.

The structural stop preserved all 328 ordered lengths, with 161 exact sequences. At 61 slots all 200 ordered lengths were right and 101 entire answers were correct. The cap at four tokens limits evidence about longer answers. Tangent recovered 90 of 192 sequences after 32 competing writes. The swapped, empty and reset controls produced zero primary hits. Missing and deleted targets stayed inactive.

### Why qualification stopped

The normal route left all tested prose losses unchanged. Forced exposure transplanted the actual recall displacement, bypassing relevance without rescaling the vector. Tangent reduced mean loss against raw by 0.668–1.115 nats, while its upper 95% limits remained 1.480–5.129 nats against a ceiling of 0.25. No reader passed. The empirical test is distinct from the pointwise mixture bound below. Neither reference prediction nor native recall alone demonstrated a joint gain. Broader language and second-backbone qualification remain blocked pending human review.

[Methods](research/alignment-v3-3/MATH.md) · [Results and uncertainty](research/alignment-v3-3/RESULTS.md) · [Qualification ledger](research/alignment-v3-3/QUALIFICATION.md) · [Resources](research/alignment-v3-3/COSTS.md) · [Independent replay](research/alignment-v3-3/REPLAY.md)

## v3.2 · Bounded memory influence

**HOLD at Stage 1.** On fresh controlled records a structural stop rule eliminated the observed length errors. The tested native reader still failed to combine reliable expression with preservation under a forced unrelated read. We froze Qwen, the bank, addressing, writer, revision logic and historical readers. The new policies operated only at readout. An independent replay checked the recorded targets, controls, selection and decisions.

### The probability floor and the native constraint

Let $p$ be the unassisted vocabulary distribution, $m$ the v2.6 B_gate distribution and $q=(1-\alpha)p+\alpha m$. Every token satisfies $\log(p_i/q_i)\le-\log(1-\alpha)$. Thus $\alpha\le1-e^{-0.25}$ protects every token at 0.25 nats. For each target and competitor we solved the affine inequality for winning probability and intersected the resulting intervals. A strict win requires a positive margin against every rival. For deterministic top-1, equality is allowed against higher token IDs.

With $\kappa=e^{-0.25}$, every distribution meeting that floor has the form $\kappa p+(1-\kappa)s$ for some distribution $s$. Concentrating the remaining mass on the requested token gives the largest possible winning margin. On the same 48 development queries per seed, the reference mixture was feasible on 44 and this upper envelope was also feasible on 44. The other four were two assignment pairs on unchanged questions. This offline reference never chose a generated token.

On the original additive residual ray, a winning gain existed on all 48 queries per seed. The variational lower bound on worst-token excess ruled out every such gain under that same pointwise requirement on all 48. Thus the original direction imposes a real constraint on the tested development inputs beyond the probability floor alone. This result concerns a specified direction and the simultaneous protection of every token. The mandatory empirical test instead measures mean harm on distinct ordinary prompts. The two questions have different quantifiers. [Full proof and precision limits](research/influence-v3-2/FRONTIER.md)

### Testing different residual directions

Both policies preconditioned the dense read by the regularized covariance of frozen output rows. The span rule bounded the range of logit changes and achieved 0/48 development sequences per seed. Contrast used smooth full-vocabulary competition with a displacement limit of 30% of the current residual norm. It achieved 47/48 per seed but already failed forced preservation on development. The registered fallback selected contrast before either fresh panel was opened. The only emitted tokens came from greedy application of the frozen normalized vocabulary head.

Two independently constructed panels contributed 24 base contexts, repeated under reciprocal assignments, related questions and two frozen seeds. Contrast produced **1,477/1,632** exact sequences, compared with 1,632 for B_gate and 1,050 for v3.0. All raw primary directions were readable and swapped, empty and reset controls had zero primary hits. Contrast first failed at token one in 143 sequences and token two in 12. The cap bound at every first mismatch and also at 95 correct first tokens. This descriptive association does not establish a causal repair. Per-task revision and capacity tests failed despite pooled accuracy above 90%.

The ten v3.1 singleton overruns came from negative interference in the ridge end coordinate. Checking valid next-ordinal membership used no new persistent bytes. On fresh capacity loads, the candidate reached the intended length on 1,376/1,376 singleton and 328/328 ordered observations. Only 282 ordered answers were exact. At 61 singleton slots even the raw first winner was wrong on five visits, a distinct high-load limitation. These nested probes share a single pool per panel.

The automatic interface left ordinary target loss unchanged on 64 prompts under two seeds. Forcing the actual donor displacement onto those prompts raised contrast loss by 3.61–8.67 mean nats per stratum, exceeding the 0.25-nat gate in every stratum. B_gate incurred more harm and v3.0 less. No reader met every mandatory gate. This supports a narrow stopping result and leaves a jointly reliable influence policy unresolved. The evidence does not establish unrestricted language generalization, efficiency, portability or production readiness.

[Preregistration](research/influence-v3-2/PREREGISTRATION.md) · [Results](research/influence-v3-2/RESULTS.md) · [Native derivation](research/influence-v3-2/MATH.md) · [Decision ledger](research/influence-v3-2/QUALIFICATION.md) · [Resources](research/influence-v3-2/COSTS.md) · [Replay](research/influence-v3-2/REPLAY.md)

## v3.1 · Read strength and the cost of a misplaced read

**HOLD.** We tested whether the same frozen numerical memory could support unrestricted ordered recall after a reset while meeting the original language-preservation criteria. We froze both readers and the full Qwen, writer, addressing and revision stack. A replay of the original v2.6 system matched all 1,824 historical primary traces, including three errors on 1,632 positive questions. To isolate the reader, both arms then used the same v3.0 parser, quarantine logic and 515,684-byte numerical stream. Reset checks across two histories gave identical full-vocabulary logits and matched the attention and recurrent checks.

### A first-token failure with a correct raw direction

For the additive reader, let $h$ denote the query residual and $r$ the bank read. With frozen RMS multiplier $D$, output matrix $W$ and positive normalization constant $\varepsilon$, define $A=WDh$ and $B=WDr$. The head computes

$$
L(b)=\frac{A+bB}{\sqrt{\operatorname{mean}((h+br)^2)+\varepsilon}}.
$$

The common positive denominator cancels for ranking. Each competitor imposes a half-line constraint on $b$ with a strict endpoint when the competitor wins ties. Intersecting those constraints with the actual cap gives the answer’s winning interval. Normalization still matters for loss. The historical blend also attenuates the base residual, so we retained both of its actual coefficients in the tests. [Derivation, cap, ties and precision](research/readout-v3-1/MATH.md)

We reconstructed all 344 archived v3.0 first-token errors. Every read was routed and its raw winner was the requested token. Every applied gain fell below the first winning threshold. On each fixed query, the capped additive forward and the historical blend each recovered that first token. The median applied gain was 0.05775 and the median threshold was 0.07417. These selected counterfactuals localize a read-strength failure against output competition. They do not estimate prospective sequence recall.

### No joint qualification on the tested interface

The paired development sweep compared 65 fractions of each query’s strength cap, transplanting exactly the same scalar to unrelated prose. Both seeds reached the 90% first-token criterion from 4/64 upward. The upper 95% limit for excess target loss stayed at or below 0.25 nats only through 1/64 and 2/64 respectively. Seven of twelve loss curves per seed were nonmonotone. Two pairs per seed admitted individual overlap. We found no jointly qualifying sampled fraction in either seed. Other policies and unsampled strengths remain unresolved.

On fresh marked tasks, B_gate achieved **1,632/1,632** unrestricted positive sequences and v3.0 achieved **1,184/1,632**. Swapped, empty and explicitly reset controls had zero primary hits. The two panels contribute 24 independent contexts, with repeated assignments, questions and frozen seeds. All 448 fresh v3.0 misses started at token one. In the separate 61-slot test both readers overran ten singleton values when the signed stop read was negative. These load measurements share one nested pool per panel.

Neither reader activated automatically on the 64 ordinary prompts repeated under two seeds, leaving target loss unchanged. Transplanting an actual donor read into each prompt raised mean loss by 69.25–78.68 nats for B_gate and 2.08–2.41 for v3.0 across strata. Every upper confidence bound exceeded the original 0.25-nat ceiling. Forced injection tests the consequences of a misplaced read. Its frequency in ordinary use remains unknown. The stronger reader therefore demonstrates bank-dependent native recall within a controlled grammar while failing mandatory preservation. Broader qualification remains closed pending human review.

[Preregistration](research/readout-v3-1/PREREGISTRATION.md) · [Results and limitations](research/readout-v3-1/RESULTS.md) · [Paired ledger](research/readout-v3-1/QUALIFICATION.md) · [Resources](research/readout-v3-1/COSTS.md) · [Replay](research/readout-v3-1/REPLAY.md)

## v3.0 · When a correct memory read fails to become the answer

**HOLD at the first qualification stage.** The prior version could revise a binding but sometimes exposed an obsolete value after rejecting a correction. It also damaged ordinary predictions when an irrelevant read was forced. This campaign measured both problems together. It retained the active-set ridge bank and fitted a small relevance and strength controller on a separate calibration split. The resulting system reliably suppressed the tested stale reads and regressed on native recall. [Preregistration](research/qualification-v3-0/PREREGISTRATION.md) · [Decision ledger](research/qualification-v3-0/QUALIFICATION.md)

### Mechanism

A unique full parse identifies the current key, relation and ordered value span using a fixed grammar. The v2.6 numerical bank persists across the reset. A failed identifiable correction leaves its numerical columns intact and marks that binding unavailable until a successful rewrite or deletion. The header, quarantine bits, checksum and bank occupy 515,684 bytes. A temporary one-byte cursor advances with actual native emissions. No historical text or answer table is available to the deployment path. [Architecture and derivation](research/qualification-v3-0/ARCHITECTURE.md)

Given a retrieved vector $r$ and ordinary residual $h$, the system forms $h'=h+g\alpha r$. Relevance is zero for invalid reads. For eligible reads the controller uses features of the current residual, membership, read magnitude and continuation state. The displacement has norm at most $4\|h\|$. The ordinary frozen final normalization and full vocabulary head generate the next token. The fit used full-head cross-entropy, a true-versus-rival margin, relevance classification and distributional preservation on negative requests. Two seeds independently selected step 32 from the registered development schedule. No inherited weights changed.

### Locating the failure

Each fresh panel has 12 independent base contexts. Both seeds reuse each panel. The 1,632 positive primary questions include matched assignments and repeated interventions. All 4,080 intended positions had membership and an open route. Scoring the unblended vector with the frozen head recovered every target on the recorded paths. The blended output produced 1,288 correct sequences. All 344 misses began at ordinal zero, before any generated prefix could have introduced an error. This isolates a loss of winning logit order at the combination of read and residual. It does not identify the optimal gain or imply that every incorrect output in other regimes has this source.

Latest answers were exact on 498/672 trials and unchanged answers on 790/960. The accumulated v2.5 comparator gave 250/672 and 960/960. Reciprocal swapped and empty controls each had zero exact hits on 1,632 positive questions. The candidate failed the required absolute floors. At 61 singletons the first raw winners were correct on 488/488 trials while only 146 complete sequences were correct. Separately, on the original v2.6 primary questions the candidate gave 1,092/1,632 against 1,629/1,632 in the archived system. All four context-clustered paired intervals for that difference lay below zero. [Analysis](research/qualification-v3-0/RESULTS.md) · [Reproducible evidence](research/qualification-v3-0/REPLAY.md)

### Preserving ordinary behavior

None of the 48 malformed replacement probes exposed a stale answer. All subsequent valid corrections committed, with 37/48 exact repaired answers. The automatic route remained closed on all 128 fresh ordinary checks. Forcing relevance open at a matched genuine request's strength changed every tested residual and 96 top tokens. Mean target NLL increased by 3.27–3.79 nats across fresh strata. All upper paired 95% limits exceeded 0.25 nats. Recomputing strength on the unrelated residual reduced the effect in a separate diagnostic. It does not pass the registered forced test.

The two-cohort integration failure closed the sentence and practical stages. No claims follow about open-ended language, cross-process retention, equal-budget practical baselines or the second backbone. The pre-scoring startup failure and no-refit continuation are [archived](research/qualification-v3-0/CONTINUATION.md). The appropriate next diagnostic is a paired comparison of the gain thresholds for first-token expression and prose preservation on new contexts. This review includes no further fitting or qualification.

## v2.6.0 · Selective revision after a context reset

**HOLD.** Equal-weight ridge cannot distinguish conflicting histories that differ only in order. A bank of active numerical columns resolves that ambiguity in the tested synthetic records. Severe language degradation under deliberately misrouted recall prevents overall qualification. [Protocol](research/mutable-v2-6/PREREGISTRATION.md) · [Full results](research/mutable-v2-6/RESULTS.md) · [Decisions and uncertainty](research/mutable-v2-6/QUALIFICATION.md)

### A current set of associations

The deployed selector, shared ordinal addresses, scaled observed output rows, signed end coordinate, confidence blend, Qwen3.6-35B-A3B Q4 parameters and native head all remain frozen. For each selected key and relation, STORE prepares an entire ordered replacement, removes any obsolete suffix and publishes the candidate only after validation. DELETE requires an explicit current request. Ambiguous addresses and full-bank growth are rejected without mutation. A separate numerical fingerprint of the selected embedding pair, the ordinal and exact address agreement establish operational membership. This finite check cannot rule out all collisions. It is independent of covariance coverage.

With $N\le61$, $U\in\mathbb R^{62\times N}$ and $V\in\mathbb R^{2049\times N}$, solve $(U^\top U+0.25I)w=U^\top q$ by transient Cholesky and read $Vw$. For fixed active columns this equals the original batch ridge solution. The coverage quadratic is $(q^\top q-q^\top Uw)/0.25$. The answer is generated from the regression output and the current residual through the ordinary vocabulary head, using only actual emitted prefixes. The system retains 515,636 bytes per stream including membership metadata and padding. One query-local byte tracks generation. Unchanged stored columns do not guarantee unchanged predictions because the fit couples them. [Proof and mechanism tests](research/mutable-v2-6/MATH.md) · [Costs](research/mutable-v2-6/COSTS.md)

### Two order interventions

The matched reciprocal task gave 96/96 latest answers versus 32/96 for frozen v2.5. With the unrelated binding and complete STORE multiset held fixed, changing only the order gave 96/96 versus 33/96. In that cleaner contrast the candidate answered both orders correctly for 48/48 context–seed pairs, compared with 0/48 for accumulated ridge. The smallest lower limit on the paired gain was 50 percentage points. The contexts were 12 new groups in each of two disjoint panels, reused across two fitted seeds and within-group interventions. Intervals resample groups separately in each stratum. These figures do not replace the historical 11/32 result on a different task.

Across primary tasks, latest recall was 670/672 and unchanged recall 959/960. Swapped and empty banks each had zero exact hits across the 1,632 positive questions. All three candidate failures began with a rejected STORE. Two evaluations of the same shorter replacement retained the outdated four-token sequence. A second relation was never admitted in one seed. On the separate saturation check the bank preserved 61/61 admitted singletons in each stratum after rejecting a new binding. In the original matched 61-attempt sweep, panel A admitted only 59. The limited conditional extension gave 64/64 on prefixed grammar and 60/64 on scripted two-hop questions using an actual generated intermediate token. These tests retain familiar field markers. [Measurements](research/mutable-v2-6/results/seal/) · [Independent replay](research/mutable-v2-6/REPLAY.md)

### Cost of an inappropriate read

All 128 ordinary carried-prompt checks bypassed memory and matched disabled Qwen. To test the consequence of a false route, the experiment applied a known memory address at the ordinary residual. Every injected residual changed. Mean excess next-token loss ranged from 59.91 to 71.92 nats across the four strata. The registered upper limit was 0.25 nats. This intervention establishes vulnerability to an inappropriate read while leaving its natural incidence uncertain. A held-out study of near-matching requests would help separate address rejection, appropriate use and interference with ordinary language. These results establish neither open-domain knowledge revision nor a compression or efficiency advantage.

## v2.5.0 · Ordered native recall after reset

**PARTIAL.** A role selector and shared ordinal addresses recovered all 9,216 sequences in the primary marked-record experiment. The first failed operation in the conditional challenge was replacing an existing binding. Only 11 of 32 changed-key answers used the new value. All 32 unchanged-key answers remained correct. [Full study](research/ordered-v2-5/RESULTS.md) · [Registered protocol](research/ordered-v2-5/PREREGISTRATION.md)

### Separating address selection from output order

The preceding study changed syntax, location and identities together. Here each of 24 twin groups appears in all eight combinations of key position, value position and wording. Two seeds and four delays reuse those groups. The field markers come from two trained vocabularies. The experiment tests movement within a controlled record grammar. It does not establish unconstrained language understanding.

Two small supervised selectors learned from 64 training groups and used frozen embeddings and their neighbors to identify the key, relation and contiguous value span. Sixteen separate groups selected the shared address family before qualification. At STORE, ordinal $p$ receives the frozen output-row direction for the observed token at that position, including the final RMS multiplier and the established value scale. The write adds one scalar end target, positive on the last token and negative before it. The unit address $u_p$ combines projected key features, a relation-dependent sign and an ordinal-specific projection. The two families use all 62 channels or separate ordinal subsets. Packing one triangle of the symmetric inverse leaves room for the end row in **515,964 bytes**. [Derivation](research/ordered-v2-5/MATH.md) · [Selector](research/ordered-v2-5/SELECTOR.md)

At READ a one-byte local cursor advances after each actual greedy emission. It is discarded at the query boundary. When the address is accepted, the inherited B_gate injects the retrieved value before the ordinary frozen final normalization and vocabulary head. A positive active end score stops generation after the current word. Four tokens is a hard ceiling. No answer IDs, oracle roles or historical text enter deployed reads. The archived reset probe matched the full fresh logits after both prior histories. [Implementation](research/ordered-v2-5/ordered25.py) · [Measurement](research/ordered-v2-5/QUALIFICATION.md)

| New task, repeated observations | Shared | Partitioned | Unchanged v2.4 |
|---|---:|---:|---:|
| Complete exact sequence | 9,216/9,216 | 8,558/9,216 | 0/9,216 |
| Correct through the intended length | 9,216/9,216 | 8,638/9,216 | 759/9,216 |
| Both keys in one assignment | 3,072/3,072 | 2,650/3,072 | 0/3,072 |
| Correct target positions | 23,040/23,040 | 22,190/23,040 | 3,225/23,040 |

The selected arm gave zero exact and zero complete-prefix hits under swapped and empty banks. It passed every registered cell in each panel and seed. Each panel contained only 12 independent twins, three per length. Agreement across every resampled twin collapses the empirical interval without eliminating population uncertainty. The historical system cannot terminate before four tokens in this test. Its earlier fixed-position result remains a different endpoint. Intact Qwen and equal-byte replay each produced the correct content on 23/40 matched questions. They shared identical input prefixes. [Paired diagnostics](research/ordered-v2-5/DIAGNOSTICS.md)

Shared and partitioned addresses both worked through eight competing chunks. With 32 presented, partitioned addresses made 658 sequence errors, including 432 early endings and 80 overruns. Both selectors rejected one competing chunk in panel B, leaving 31 committed competitors there. On absent keys, shared addresses stayed inactive in all 96 probes. On all 128 carried ordinary-language checks they also stayed inactive, giving zero measured excess NLL. This leaves language quality under active injection unresolved. [Resources and scope](research/ordered-v2-5/COSTS.md)

### Why replacement remains unresolved

The primary gates opened 576 fresh challenge trials. The original targets remained readable with up to 32 associations present. Only the initial keys were queried. The additional relation and prefix-wording checks passed. Replacement scored 43/64 when counting unchanged keys, including only 11/32 on the key actually changed. At the raw read, only 13/32 retrieved sequences encoded the new winner throughout. Returning to the original answer succeeded, but the original then had two writes against one.

For equal-weight ridge with column matrices of addresses $U$ and values $V$, the exact fitted state satisfies $S=VU^\top(0.25I+UU^\top)^{-1}$. Two conflicting writes to the same address contribute $(v_A+v_B)u^\top$ to the numerator in either order and $2uu^\top$ to the Gram matrix. Recency cannot be recovered in general from these order-invariant statistics. The observed replacement sequence tested one direction. A counterbalanced reverse-order intervention on fresh data is the next informative test. [Revision analysis](research/ordered-v2-5/REVISION.md) · [Reproduction](research/ordered-v2-5/REPLAY.md)

The sections below retain the findings and decisions of their original releases.

## v2.4.0 · Write-time alignment for native recall

**PARTIAL.** Frozen Qwen recovered every stored one-token answer in the fixed-position experiment after a true reset. Moving key or value positions broke recall. On two-token answers the system repeated the item instead of generating its color first. The primary score qualifies a narrow form of associative copying. The two required extensions failed. [Results and limitations](research/alignment-v2-4/RESULTS.md) · [Preregistration](research/alignment-v2-4/PREREGISTRATION.md)

### Intervention

The previous study found that an answer often ranked first among 32 candidates while losing to a different vocabulary token. This experiment changed the value at the moment the fact was visible. With frozen vocabulary row $w_y$ and diagonal RMS scale $D$, let $a_y=Dw_y$. The shared positive RMS denominator preserves the ranking. Encoder B uses the unit direction of $a_y$. Encoder C maximizes the minimum normalized separation from other rows under a unit norm constraint. For distinct rows the optimal radius is the distance from the origin to the convex hull of normalized differences $(a_y-a_j)/\|a_y-a_j\|_2$. A duplicate target row rules out a strict winner. Exhaustive rival scans, numerical safeguards and actual native logits check the constructed directions. [Proof and numerical limits](research/alignment-v2-4/MATH.md)

The same recursive ridge update stores the scaled direction in 523,280 carried bytes. The deployed query uses only current features and numerical state. For retrieval $r=cv_y+e$, a positive $c$ and $\|e\|_2<c\gamma$ suffice to keep the target ahead. With $z=bh+\alpha r$ and positive $\alpha$, the corresponding conservative test is $\|bh+\alpha e\|_2<\alpha c\gamma$, allowing also for measured reconstruction error. It certified none of the selected system's blended wins. Direct head evaluation is therefore essential. This experiment builds on work on [output attainability](https://aclanthology.org/2022.acl-long.465/) and [recursive associative updates](https://arxiv.org/html/2610.15185v1). It makes no claim of priority.

### Evidence and counterfactuals

The two development-fitted scalars controlled read confidence and query attenuation. The registered rule chose the simpler gated row encoder before qualification. The local Q4 backbone, vocabulary weights, adapter and address maps stayed frozen. Two disjoint panels supplied 48 twin groups and 96 new answer tokens. Both fits reused each panel. The same groups recurred over delays, so counts below represent repeated outcomes. Each panel and seed passed independently under the registered criteria. [Selection](research/alignment-v2-4/SELECTION.md) · [Paired intervals and gate ledger](research/alignment-v2-4/QUALIFICATION.md)

| Matched endpoint | Inherited v2.2 D on new streams | Selected B_gate |
|---|---:|---:|
| Immediate crossed unrestricted | 209/384 | 384/384 |
| Immediate both keys correct | 48/192 | 192/192 |
| Both keys after 32 competing writes | 43/192 | 192/192 |
| Unrestricted across the grid | 2,211/4,032 | 4,032/4,032 |
| Restricted to 32 across the grid | 3,844/4,032 | 4,032/4,032 |
| Swapped or empty, unrestricted | 0/4,032 each | 0/4,032 each |

Holding the inherited readout fixed while changing the stored value to B raised immediate one- and two-fact recall from 312/576 to 576/576. The supplementary paired improvement was 45.83 percentage points [37.67, 53.99]. C increased geometric clearance without adding a top-1 win. Its median gated one-fact STORE took 2.217 seconds against 0.164 for B on two paired measurements. Both direct blends also achieved perfect primary recall, but both failed ordinary-language preservation. B_gate's worst upper 95% bound on excess target NLL was 0.0057 nats on the small prompt panels. This separates the gate's observed preservation benefit from the recall gain. Intact Qwen and equal-byte replay each scored 236/432 on the matched subset. All those histories fit in the replay ring. [Transitions](research/alignment-v2-4/TRANSITIONS.md) · [Costs](research/alignment-v2-4/COSTS.md)

### Boundary of the evidence

Each panel and seed produced 8/16 exact answers on varied grammar and 0/16 on two-token generation. Across fits, changing wording while preserving the structural positions gave 32/32. Moving at least one selector away from the intended token gave 0/32. These templates also differ in identities and syntax. The breakdown is descriptive. In all 64 free-running two-token cases the model generated the noun twice. The first unresolved problem is locating the correct key and value under structural variation, followed by expressing an ordered sequence. Additional capacity, revision and composition studies remain blocked. The older sections below preserve the decisions and tests of their respective releases. [Raw extension predictions](research/alignment-v2-4/results/seal/extended_predictions.jsonl) · [Reproduction](research/alignment-v2-4/REPLAY.md)

## v2.3.0 · Native recall and bounded output geometry

**HOLD.** A numerical bank can affect Qwen’s native answer after a true reset, yet the stored answer still frequently loses to an unrelated vocabulary token. The selected read controller and the direct v2.2 checkpoint each gave 181/384 correct immediate crossed answers and 44/192 correct two-key assignments on the same new streams. The selected reader ranked the target first among 32 candidates on 382/384. Swapped and zero banks each scored 0/384 unrestricted. The original v2.2 result below describes its own held-out identities. [Study and paired error transitions](research/reliable-v2-3/RESULTS.md)

| Fresh panel and seed | Immediate individual, v2.3 / direct v2.2 (of 96) | Immediate both keys, v2.3 / direct v2.2 (of 48) | After 32 competing writes, v2.3 / direct v2.2 (of 96) |
|---|---:|---:|---:|
| A · 201 | 36 / 36 | 8 / 6 | 36 / 35 |
| A · 202 | 41 / 41 | 12 / 8 | 42 / 38 |
| B · 201 | 52 / 55 | 13 / 16 | 51 / 55 |
| B · 202 | 52 / 49 | 11 / 14 | 52 / 49 |

The two seeds share each panel’s 24 contexts. All 56 paired correct-bank advantages over swapped and zero states had positive lower confidence bounds. None of the 56 paired individual-accuracy intervals favored the selected reader over v2.2 with a strictly positive lower bound. Two favored the historical reader, both for single facts after eight distractor associations at seed 201. The delayed absolute floor failed in all 48 comparisons. Relative retention passed in 45/48 and ordinary-language preservation in 4/4. All 203 unrestricted errors immediately and all 203 after 32 competing writes went to tokens outside the candidate set. The matched plain controller scored 180/384 immediately and 181/384 after those writes. [All controls, uncertainty and regressions](research/reliable-v2-3/QUALIFICATION.md)

The study fixed the Qwen backbone, ridge writer, address maps, value encoder and 523,280-byte per-stream state. Development matched plain and region-supervised controllers at widths 4, 8, 16 and 32. Both inherited the same earlier supervision in v2.2 D. We required the target logit to exceed each rival by at least one unit after the actual final RMS normalization. At fixed read basis, the inequalities define second-order cones. Full-vocabulary separation and a forward pass through the native head validated witnesses inside a coefficient box, a bounded displacement and a halfspace limiting near-cancellation. Unresolved searches supply no infeasibility certificate. Sparse rival cuts from verified training cases supplied region supervision. No target IDs or privileged coefficients entered the deployed reader. [Derivation](research/reliable-v2-3/MATH.md) · [Training and selection](research/reliable-v2-3/DEVELOPMENT_RESULTS.md)

At width 32, the target-aware solver reached the required margin on 32/32 monitoring queries and both questions in 16/16 assignments in each seed. On those same questions the width-32 plain controllers produced 19/32 unrestricted wins for each seed and the region-supervised controllers produced 11/32 and 18/32. This identifies a coefficient-prediction limitation on those monitored contexts. On the sealed panels the first demonstrated failure is immediate unrestricted answer selection. Its precise cause on every unseen item remains open. The grammar and multi-token extension received zero trials. Capacity, revision, compositional transfer, cross-backbone deployment and comparative benchmark utility remain unqualified. Development and qualification took 141.03 wall minutes in total, with a sampled peak of 19.615 GiB. [Geometry results](research/reliable-v2-3/GEOMETRY_RESULTS.md) · [Measured costs](research/reliable-v2-3/COSTS.md) · [Related memory and output-head research](research/reliable-v2-3/PRIOR_WORK.md) · [Reproduction](research/reliable-v2-3/REPLAY.md)

## v2.2.0 · Historical native expression study

**v2.2.0 · HOLD at human review.** Can the same stored binding win against the whole native vocabulary if only its readout changes? Two v2.1 ridge writers, their address and value maps, the 523,280-byte carried state and all Qwen weights remained frozen. Development compared the unchanged readout, scalar gain, a low-rank direction and background correction, and a bounded four-direction readout. The latter was selected after 384 updates per fitted arm and seed. Its training combined native objectives, a hinge on the weaker of the two crossed answers, and imitation of validated interventions on training examples. At inference it received the carried numerical memory and current query. Each answer used the full frozen vocabulary head after a true context reset. [Study results](research/expression-v2-2/RESULTS.md) · [Measured costs](research/expression-v2-2/COSTS.md)

| Held-out panel and seed | Single native, immediate | Crossed native, immediate | Matched v2.1 crossed, immediate | Both immediate keys, native | Both immediate keys, 32-way | Crossed native after 32 competing writes | Matched v2.1 after 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · 201 | 28/48 | 56/96 | 38/96 | 14/48 | 43/48 | 58/96 | 35/96 |
| A · 202 | 29/48 | 63/96 | 36/96 | 19/48 | 40/48 | 63/96 | 37/96 |
| B · 201 | 32/48 | 64/96 | 39/96 | 20/48 | 45/48 | 65/96 | 38/96 |
| B · 202 | 29/48 | 59/96 | 36/96 | 17/48 | 40/48 | 57/96 | 35/96 |

Each panel contained 24 independent twin contexts and was shared by both training seeds. At 32 competing writes the paired 95% intervals for the unrestricted crossed gain over v2.1 were +12.50 to +35.42 and +14.58 to +39.58 percentage points in A, and +17.71 to +39.58 and +14.58 to +32.29 in B. Swapped and zero banks yielded zero native hits in these four cells. Both intact Qwen and equal-byte replay answered 11/16 immediate crossed reference questions in A and 13/16 in B. Those ordinary-context comparators used the prespecified four-group subset. [Native controls, intervals and gate ledger](research/expression-v2-2/QUALIFICATION.md)

On the development monitor groups, the original readout produced 4/16 and 8/16 correct native answers. Target-aware scalar gain yielded 7/16 and 10/16. A validated four-direction intervention yielded 11/16 and 13/16. These per-query witnesses show that direction and gain can change the winner with the stored bank fixed. The deployable reader learned shared coefficients on separate identities. On the sealed crossed trials, every miss immediately and after 32 competing writes went to a word outside the candidate set. In A, seed 202 lost one immediate crossed 32-way hit relative to v2.1 even as unrestricted hits increased from 36/96 to 63/96. These observations locate a measurable output-competition problem and leave the cause of individual remaining misses open. [Geometry and upstream controls](research/expression-v2-2/GEOMETRY_RESULTS.md)

All eight immediate accuracy cells missed 80% and all 28 crossed conditions missed the 80% both-key requirement. Correct versus swapped and zero passed in all 56 panel, seed and task combinations. Relative retention passed in 46/48 delayed combinations and the absolute 65% floor in 9/48. Both language conditions passed in all four panel-and-seed combinations on 32 authored prompts per panel. The highest upper 95% bound on carried-state excess NLL was +0.1102 nats, below the +0.25 tolerance. The varied-position and two-token extension remained closed. The archived native outcomes cover fixed-format synthetic single-token assignments. [Raw evidence and replay scope](research/expression-v2-2/REPLAY.md)

**v2.1.0 · HOLD at human review.** A recursive ridge memory with a learned readout correction helped frozen Qwen recover unseen one-token bindings after 32 competing writes. It still missed the 80% unrestricted recall requirement immediately after storage. Each tested fact supplied its key at a known position and its value at the end of the statement. The query began from a true context reset. Only the 523,280-byte associative state carried information from the writes. [Study results](research/interference-v2-1/RESULTS.md) · [Resource measurements](research/interference-v2-1/COSTS.md)

| Held-out panel and seed | Immediate single, full vocabulary | Immediate crossed, full vocabulary | Both immediate crossed answers, full vocabulary | Both immediate crossed answers, 32-way | Crossed after 32 competing writes, full vocabulary | Frozen v2.0 on the same delayed questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 201 | 19/48 | 35/96 | 7/48 | 42/48 | 33/96 | 3/96 |
| A · 202 | 16/48 | 32/96 | 5/48 | 44/48 | 31/96 | 2/96 |
| B · 201 | 19/48 | 39/96 | 9/48 | 44/48 | 39/96 | 3/96 |
| B · 202 | 18/48 | 41/96 | 10/48 | 44/48 | 42/96 | 1/96 |

Each panel had 24 independent context groups. Each group supplied two assignments and each crossed assignment supplied two questions. Both training seeds shared the panel contexts. After 32 competing writes, the paired 95% intervals for the unrestricted advantage over the frozen v2.0 checkpoints were +18.75 to +44.79 and +18.75 to +42.71 percentage points in A, and +25.00 to +51.04 and +30.21 to +56.25 in B. All four panel-and-seed combinations preserved at least 80% of immediate crossed accuracy under the registered paired lower-bound test in this condition. All four missed the separate 65% absolute floor. Swapped and zero states yielded zero unrestricted hits on the immediate single, immediate crossed and 32-competing crossed questions in each panel and seed. [Matched native comparisons](research/interference-v2-1/MECHANISMS.md) · [Qualification gates](research/interference-v2-1/QUALIFICATION_GATES.md)

The 32-way scores rerank the same native logits over the registered alternatives. The unrestricted scores use Qwen’s global winner. On the selected immediate and 32-competing crossed tasks, every unrestricted miss went to a token outside the candidate set. The paired cue-logit interaction remained positive, while the full-vocabulary margin against the strongest rival was often negative. Across the four panel/seed samples, the median full margin after 32 competing writes was −0.85 logits. The corresponding frozen v2.0 median was −6.32. This identifies output competition in the measured decisions. A decomposition of these scores cannot uniquely assign the remaining error to storage or the readout. [Query-level joint audit](research/interference-v2-1/JOINT_SEAL.md) · [Margin and rank distributions](research/interference-v2-1/MECHANISMS.md)

Each panel and seed passed the ordinary-language check on its 32 authored next-token prompts. The registered broader-grammar and two-token extension received zero trials after the primary gates failed. Qualification ends at human review. [Decision ledger](research/interference-v2-1/QUALIFICATION_GATES.md) · [Public verification and replay](research/interference-v2-1/PUBLIC_REPLAY.md)

**v2.0.0 · PARTIAL.** Can an internal matrix make frozen Qwen produce a newly assigned word after its context resets? In two held-out synthetic grammars, the correct matrix gave **11/32 and 9/32** unrestricted single-fact answers in panel A and **14/32 and 15/32** in panel B across two training seeds. Swapping the matrix or zeroing it yielded **0/32** in each case. The lower 95% paired confidence bounds on the unrestricted gains were +18.75, +12.50, +31.25 and +31.25 percentage points, respectively. The initial bank-dependent native recall milestone passed. The 80% full-vocabulary criterion failed at zero delay. After 32 additional writes, unrestricted crossed recall fell to **0–3/64** across panels, seeds and both interference conditions. [Qualification and intervals](research/associative-v2/QUALIFICATION.md) · [Independent recount](research/associative-v2/results/seal_recount.json)

The v2 interface carries a 512 KiB matrix and learns separate write-key, write-value and read-key maps. Development compared delta-rule and additive writers and selected a bounded additive writer with a query-gated read. It uses the current fact’s first frozen block, the current query’s final residual, and Qwen’s original vocabulary head. The key occupies a known early position and the value ends the fact. The item identities are new to the experiment splits. Both seeds already recovered 8/16 unrestricted development answers before fitting. These results support immediate recall for the tested format. They leave the separate contributions of initialization and training, free-form fact extraction, and reliable retention open. The historical six-block packet graft below is a different architecture. [Design and derivation](research/associative-v2/DESIGN.md) · [Development ablations](research/associative-v2/DEVELOPMENT.md) · [Decision and costs](research/associative-v2/RESULTS.md)

**v1.9.0 · HOLD.** Untouched Qwen answered 24/24 single-fact and 48/48 crossed questions over its whole vocabulary on the new development format. The intact four-cell interaction was +2.987 logits (95% group interval +2.481 to +3.550). In four single-fact cases, the target-labeled mathematical oracle achieved rank one at certified displacement norms of 6.1655–8.9410. The historical graft with a correct bank displaced the final normalized state by more than twice the minimum norm in each case. Its displacement had cosine −0.0331 to +0.0412 with the oracle direction and the intended word ranked 2,079th–6,174th. This final-head measurement uses untouched reset as the origin, so it includes the ordinary effects of the graft. [Numerical oracle and rank evidence](research/causal-v1-9/ORACLE_RESULTS.md) · [Mathematical derivation](research/causal-v1-9/MATH.md)

**v1.8.1 archive correction.** The two-fact scorer indexed answers by statement position in four groups where the question asked about the other person. Replaying the original predictions against the named person changes intact unrestricted recall from 14/32 to **5/32** (95% group interval 3.125–28.125%) and gives **8/32** among 32 candidates (9.375–40.625%). The fixed-order interaction remains −0.821 logits. Correct, donor and zero bank each scored 0/8 with the recipient target held fixed. Including 40 packet calls gives 384 forwards and 4,584 token positions. The independent raw-row recount reproduces the five failed causal sites and the developmental HOLD. The updated worker evaluates a real donor forward in the training loss and requires both language preservation and native accuracy. Those conditional training paths were unexecuted in v1.8. [Correction and raw provenance](research/correction-v1-8-1/RESULTS.md) · [Portable replay](research/correction-v1-8-1/REPLAY.md)

## Abstract

Can a frozen decoder use a persistent bank of vectors to recall a cue after its ordinary context resets? On a local Qwen3.6-35B-A3B checkpoint, an external classifier identified the cue from the frozen bank on **558 of 768** held-out streams (72.66%, uniform chance 3.125%). The task reused 32 cue identities and varied three distractors. On a separate 100-cue panel, Qwen's own vocabulary head recovered **1/100** with the correct bank, **1/100** with a swapped bank, **1/100** with untouched Qwen and **0/100** with six-block mean pooling. The paired interval for the correct-bank likelihood advantage includes zero. The classifier establishes that cue information was accessible to a fitted readout under these conditions. How much of it Qwen can use remains unresolved.

A fresh matched comparison addressed the difference in candidate sets and streams. All readers ranked the same 32 cue IDs on 100 new streams. The frozen external decoder recovered **69/100** with its own bank and **1/100** with the paired donor's bank. Qwen's native head recovered **5/100** in both conditions. The positive result concerns the explicitly queried external readout. [Matched-panel evidence](evidence/matched/RESULTS.md)

On another 100 streams covering **64 previously untested cue identities**, a reader without labeled examples of those identities recovered **4/100** among 32 candidates, versus **2/100** after swapping banks and **4/100** after zeroing them. Neither replication met the transfer criterion. Qwen with an intact history recovered **71/100** among the candidates and **29/100** over the full vocabulary. Supplying the true cue twice in ordinary context raised those counts to **99/100** and **96/100**. Bank identity changed query logits in every twin pair, but the native packet path yielded no unrestricted hits. [Preregistered unseen-cue study](evidence/unseen_v1/RESULTS.md)

With the grammar and distractors matched across familiar and new cues, the first unresolved measurement was **immediately after storage**. A reader calibrated on separate reference contexts achieved 62.50% and 53.12% balanced two-choice accuracy on familiar cues in two replications, and 65.62% and 56.25% on unseen cues. Neither domain met the prespecified criteria in both replications. Ordinary Qwen with intact context chose the correct member of every twin. The evidence leaves open whether the writer supplied too little usable identity or the reader extracted too little of it. [Matched component diagnostic](evidence/diagnostic_v1_1/RESULTS.md)

A subsequent qualification campaign traced the first replicated decline to the **first writer input-to-deposit transition**. All four keyed panels had perfect two-choice discrimination at that input. The paired decline at the deposit ranged from 21.88 to 43.75 percentage points. A fresh original-grammar positive control still yielded 41/64 correct versus 0/64 swapped. Transferable recall, native transfer, capacity across the tested grid and practical utility remained unqualified. [Qualification results](evidence/qualification_v1_2/RESULTS.md)

The v1.3.0 diagnostic found that cue identity was accessible in the direction of the first sparse deposit. With a reader enrolled on separate reference contexts for all candidates, the normalized sum across slots yielded **46/64 familiar and 61/64 unseen** correct among 32 choices. A reader on the same deposit flattened in slot order yielded **3/64 and 9/64**. This first-write result exposes sensitivity to the choice of measurement. Recall after later writes and use by Qwen's native head remain separate questions. [First-writer results](evidence/first_writer_v1_3/RESULTS.md)

The v1.4.0 study followed the cue through the next four storage writes and into Qwen's reset query. The enrolled normalized slot-sum reader identified **56/64 familiar and 64/64 unseen** cues at commit, versus **1/64 and 0/64** with swapped banks. The first replicated loss of discrimination was from the committed bank to the first query-time read injection. Native recall remained **2/64 under 32-way restriction and 0/64 unrestricted** in both domains with correct, swapped or zero banks. A rank-four conditional Jacobian lens failed counterfactual validation at every tested site across replications, leaving the output-relevant transport unresolved. [Transport qualification](evidence/transport_v1_4/RESULTS.md)

A further first-read study localized the first replicated decline to the frozen read-output projection. Its input mixture distinguished every tested twin pair in balanced two-choice. Its output scored 51.56% familiar and 73.44% enrolled unseen. Every tested magnitude-matched intervention missed the rescue criteria for native output. Two genuinely cue-free chunks also exposed a separate retention decline when writes continued. [Read-channel results](evidence/read_v1_5/RESULTS.md)

Version 1.6.0 tested whether the first read projection had erased the cue and whether two small changes could improve native recall. On 64 historical single-fact streams, inverting the projection recovered every 32-way decision of the externally enrolled mixture reader. On a fresh two-fact task, the selected native read interface with gated writes retrieved **2/48** cues among 32 candidates with the correct bank and **2/48** with its twin's bank, with zero unrestricted hits. Untouched Qwen given the entire history retrieved **40/48** among candidates and **1/48** unrestricted. The gate preserved bank separation over 32 intervening chunks. A cue-specific advantage at the native output remained unresolved even at zero delay. [Completed v1.6 qualification](evidence/native_v1_6/RESULTS.md)

Version 1.7.0 used natural single-token answers and a task on which untouched Qwen demonstrated immediate recall in ordinary context. In each of two fresh panels, intact Qwen answered **8/8** single-fact queries correctly across its full vocabulary. The selected packet interface answered **0/8** with its own bank and **0/8** with the donor bank, even among 32 candidates. A separate historical-graft audit tested which value belonged to which key. None of its 45 measured stage readers passed the binding criterion in either replication. The failure is observable at the immediate native output. Its location within encoding, keyed access or answer production remains unresolved. [v1.7 binding results](evidence/binding_v1_7/RESULTS.md)

Version 1.8.0 separated a readable intact residual from an injection that restores the native answer. On eight fresh development groups, intact Qwen answered **16/16** single-fact prompts. Swapping the final normalized residual reproduced the donor logits in **8/8** groups, and swapping the layer-40 post-MLP state restored the donor answer in **8/8**. Neither swap is a splice, and neither counts as memory. All five splice terminals failed the causal rule. The closest, layer 34, reached the restoration count in **4/8** groups and the donor answer in **1/8**. The carried packet scored **0/8** with its own bank, a swapped bank, or a zero bank. No bridge was trained, and the sealed panels were not scored. A failed linear probe is an unmeasured site. It is not evidence that the fact was absent. [v1.8 development result](research/observability-v1-8/RESULTS.md)

## 1. Historical packet implementations

A **packet** is one vector in a persistent bank. In the local graft, **block** means a contiguous group of frozen Qwen layers, and **packet** means state in the learned interior. Training adjusts how the graft writes and reads. The packet contents themselves evolve by recurrence.

| Property | Public PyTorch toy | Local Qwen graft used for the measurements |
|---|---|---|
| Structure | Six parallel attention/FFN branches receive the same embeddings. A learned output head consumes their concatenation. | One sequential, 40-layer hybrid decoder of width 2,048. Six blocks have 7, 7, 7, 7, 6 and 6 layers. Each hook acts on the residual stream after a whole block, preserving the order of attention, Gated DeltaNet and MoE operations. |
| Write and read | Six branch summaries contribute to one update per forward pass. Defaults are 32 slots, top-4 and decay 0.95. Learned affine LayerNorm transforms deposits. | Five between-block splices. Each uses a causal prefix mean, sparse top-4 deposits into 64 slots, decay 0.9, and an attention read over all slots followed by a residual addition. Each deposited row is capped at unit Euclidean norm. |
| State and gradients | A single near-zero packet parameter is shared across the batch. Summaries average across time and examples. A detached in-place copy commits the updated bank. The optimizer includes all model parameters. | Each lane starts with its own copy of near-zero state. Each prefix reads and writes its bank through five splices. Only the final prefix's bank carries into the next chunk. The historical fit trained only splice projections. Version 1.6 froze them and fitted separate read-interface coefficients. |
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

## 5. Retention and recall for held-out cue identities

The preregistered study used two disjoint 32-cue alphabets and independent synthetic context seeds. Each replication comprised 25 twin pairs. Only the value of the queried fact differed within each pair. Histories contained one or two keyed facts, zero or two extra neutral tokens and, on half the streams overall, a later four-token delay chunk. All evaluated cue and neutral IDs fell outside the previous packet study's input domain. The base model already had vocabulary entries for these IDs. The study measured generalization of the frozen packet system; the checkpoint's pretraining exposure is unknown. [Protocol fixed before scoring](https://github.com/jacksonjp0311-gif/interior-web-transformer/tree/9b33406ecd811022c6644e4ee62e5d89b36264d1/evidence/unseen_v1) · [Input receipt](evidence/unseen_v1/inputs-receipt.json)

The original ridge classifier could emit only the original 32 IDs. The new primary reader used its centered scores to combine those 32 frozen input embeddings and then ranked token embeddings by cosine similarity. It could rank all 248,320 tokens without labeled reference banks for the new identities. The direction being scored lies in a subspace of dimension at most 31, and the reader does not consume the requested key. A separate key-aware diagnostic received 128 labeled two-token reference banks, one per candidate and key in each alphabet. Its nearest-template result measures decoding with candidate enrollment.

| Frozen condition, 100 streams | 32-way hits | Full-vocabulary hits |
|---|---:|---:|
| Embedding reader, correct / swapped / zero bank | 4 / 2 / 4 | 0 / 0 / 0 |
| Native head, correct / swapped / zero incoming bank | 4 / 4 / 4 | 0 / 0 / 0 |
| Untouched Qwen, query only after reset | 4 | 2 |
| Ordinary Qwen, intact history and query | 71 | 29 |
| Ordinary Qwen, true cue demonstrated twice | 99 | 96 |
| Native logits minus zero-bank logits, correct / swapped | 4 / 3 | 0 / 0 |
| Enrolled template after history, correct / swapped | 8 / 3 | — |
| Enrolled template before query, correct / swapped | 7 / 4 | — |

The primary reader's correct/swapped/zero counts were **1/0/2** and **3/2/2** in the two 50-stream replications. Across all 100 streams its correct-minus-swapped effect was **+2 percentage points** (paired 95% interval **0 to +5**), and correct minus zero was **0** (**−5 to +5**). The correct-minus-swapped interval touched zero in both replications. Both failed the prespecified criteria. The 32-way uniform-guess rate is 3.125%. Neither reader tested here establishes transferable recall without new-identity examples. [All predictions](evidence/unseen_v1/predictions.jsonl) · [Paired intervals and qualification](evidence/unseen_v1/summary.json)

**Retention.** Changing just the target changed the bank in all 50 pairs. In the delayed pairs, the ratio of pre-query to post-history distance between twin banks ranged from 0.59045 to 0.59061, close to the isolated-amplitude factor $0.9^5$. This descriptive agreement on one short delay supplies no general contraction result. The enrolled template recovered five of 50 delayed cues immediately after storage and four just before the query. One stream gained a hit and two lost one, a paired change of −2 points (95% interval −8 to +4). Even immediately after storage the available template supplied little evidence of accessible identity. Pre-query correct minus swapped was +3 points (−2 to +8).

**Retrieval and answer production.** Swapping the bank changed some query logits in every pair. It changed zero 32-way native winners and two unrestricted winners, both between incorrect tokens. The mean true-target log-probability shift, correct minus swapped, was −0.00409 nats. The intact-history and answer-exposed controls show that Qwen could select and emit the unseen IDs from ordinary context. The 71 versus 29 intact-history hits also show how much candidate restriction mattered. On the 50 two-fact streams Qwen selected the unqueried value 12 times among the candidates, compared with once when the answer was demonstrated. The evidence places a practical limitation somewhere along storage, retrieval and use of the bank after reset. It leaves the individual writer, retrieval rule and residual-to-vocabulary mapping unresolved. Untouched Qwen had two unrestricted hits after reset and the graft had zero, a small observed regression on this panel.

**Scope.** Each interval resamples twins together, preserving the two replication sizes for pooled estimates. Both panels share the same fitted graft and base model. Cue identities, neutral tokens, task format and external reader all changed relative to the historical 69/100 comparison. The difference between panels cannot identify the effect of cue novelty alone. One-/two-fact, distractor, delay and position breakdowns are exploratory. Only one four-token delay and two adjacent vocabulary bands were tested. [Factor breakdowns, uncertainty and limitations](evidence/unseen_v1/RESULTS.md)

## 6. Where cue discrimination first falls short

The v1.1.0 diagnostic held the single-fact grammar, key, sequence lengths, neutral tokens and delays fixed across a familiar pair and an unseen pair in every evaluation context. The 128 streams comprised 32 independent contexts, 16 per replication. Each replication covered all 32 familiar cues and a distinct set of 32 new cues. For both domains, the primary reader obtained labeled reference banks in two separate prototype contexts and a third calibration context. Its 32-way scores are cosines scaled by the reference dispersion. This measures discrimination with enrollment. The v1.0.0 reader without enrollment and the historical familiar-only ridge were secondary controls. [Public preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/00b4d08ccad6988f1713e73a683bb1e6ae976d5e) · [Calibration record](evidence/diagnostic_v1_1/calibration.json)

For twins carrying $a$ and $b$, the symmetric margin is half the difference between the two banks' preferences for $a$ over $b$. It cancels a common score preference. Balanced two-choice accuracy gives equal weight to both lanes and half credit for ties. A small correct movement in both scores can produce a positive margin without changing the winning cue in either lane. Strong discrimination required at least 65% balanced accuracy, an accuracy lower endpoint above 50%, and a positive margin lower endpoint in each replication. Each of 20,000 bootstrap draws kept both domains and both lanes of a context together.

| Primary reader immediately after storage | Balanced two-choice accuracy, 95% interval | Mean symmetric margin, 95% interval |
|---|---:|---:|
| Familiar, A | 62.50% [50.00, 75.00] | 0.487 [0.223, 0.754] |
| Familiar, B | 53.12% [43.75, 62.50] | 0.211 [−0.069, 0.510] |
| Unseen, A | 65.62% [50.00, 81.25] | 0.594 [0.275, 0.964] |
| Unseen, B | 56.25% [43.75, 68.75] | 0.166 [−0.167, 0.536] |

**Encoding or measurement is the first unresolved component.** The pooled storage margins were positive for familiar cues (0.349, interval 0.155–0.549) and unseen cues (0.380, 0.146–0.638). The enrolled reader's pooled 32-way scores on unseen cues also favored the correct bank, **11/64** versus **4/64** swapped and **2/64** zero. The correct-minus-swapped advantage was 10.94 percentage points (1.56–21.88). These secondary and pooled observations show cue sensitivity on this panel. The replication rule for strong discrimination failed in both domains. The original ridge reader on the new familiar grammar recovered **9/64** immediately after storage. Its **69/100** result in Section 4 used a different history and task. [Paired measurements](evidence/diagnostic_v1_1/pairs.jsonl) · [All distributions and decisions](evidence/diagnostic_v1_1/summary.json)

**Retention and query writes.** Pooled mean twin-bank distance fell from 0.290 at storage to 0.111 before query and 0.066 after an ordinary query on familiar cues. On unseen cues it fell from 0.304 to 0.114 to 0.068. The read-only intervention disabled writes and decay while retaining the five frozen residual reads. Its post-query bank matched its pre-query bank bit for bit. For unseen cues its post-query two-choice advantage over normal writes was 3.12 points in each block, with intervals of 0–9.38. For familiar cues it was 6.25 points in A and zero in B. Neither domain met the replicated 10-point query-interference criterion. Bank differences and margins attenuated. The gates for loss following strong initial discrimination, a familiar-cue advantage, and isolated native readout failure all remained unmet.

| Native head or production control | Familiar two-choice | Familiar 32-way / full hits of 64 | Unseen two-choice | Unseen 32-way / full hits of 64 |
|---|---:|---:|---:|---:|
| Ordinary writes, correct bank | 50.00% | 2 / 1 | 50.00% | 3 / 0 |
| Ordinary writes, swapped bank | 50.00% | 4 / 1 | 50.00% | 2 / 0 |
| Ordinary writes, zero incoming bank | 50.00% | 2 / 0 | 50.00% | 2 / 0 |
| Read-only query, correct bank | 48.44% | 2 / 1 | 48.44% | 2 / 0 |
| Untouched query after reset | 50.00% | 2 / 0 | 50.00% | 2 / 0 |
| Ordinary Qwen with intact context | 100.00% | 60 / 53 | 100.00% | 62 / 24 |
| True cue demonstrated twice | 100.00% | 64 / 64 | 100.00% | 64 / 62 |

Qwen could distinguish the two cues in intact context while still choosing another token over the target in unrestricted generation. This was especially pronounced for the unseen IDs. The answer-exposed control establishes that the head could emit almost all these tokens when demonstrated. The two replications share one checkpoint and fit, and the intervals condition on the reference contexts and fixed cue alphabets. Only two short delays and one synthetic grammar were evaluated. [All native controls and uncertainty](evidence/diagnostic_v1_1/RESULTS.md) · [Raw scores and winners](evidence/diagnostic_v1_1/predictions.jsonl)

## 7. Inside the writer and across tasks

The v1.2.0 campaign observed the causal prefix mean presented to each writer, the reconstructed capped sparse deposit and the resulting packet bank. At each of the five splices the reconstruction was checked against the real recurrence. The fifth updated bank matched the carried state. Two replications used fresh paired contexts, separately calibrated readers, and disjoint unseen cue alphabets. The original copy grammar served as a positive control with its historical frozen reader. It yielded **41/64** familiar-cue hits with the correct bank, **0/64** swapped and **2/64** zero. Its two replications both passed. [Published preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/a8d74e054fc248510386e61281fb071bdcb21d44) · [Writer measurements and controls](evidence/qualification_v1_2/WRITER_RESULTS.md)

**The first measurable loss is at the transition from the first writer input to its sparse deposit.** With a reader calibrated from independent labeled examples for each candidate, the first input gave 100% balanced two-choice accuracy in all four panels. The paired 95% intervals below resample independent contexts. Each includes both twin lanes. A positive value means a decline at the deposit.

| Input minus first deposit, percentage points | Replication A [95% interval] | Replication B [95% interval] |
|---|---:|---:|
| Familiar cues | 40.63 [28.13, 53.13] | 37.50 [25.00, 46.88] |
| Unseen cues | 21.88 [9.38, 34.38] | 43.75 [31.25, 56.25] |

The paired decline passed the material-drop criterion for both domains at every splice. The unseen second deposit and third updated bank still met the strong discrimination criterion. The final committed bank fell short in both domains. This locates the earliest loss under the frozen measurement. The transformation combines value projection, addressing, selection and capping, and the reader changes representation at that boundary. The evidence leaves their individual contributions unresolved. On the committed bank the enrolled reader recovered 2/64 familiar and 10/64 unseen identities among 32 candidates. The separate reader without new-cue examples recovered 7/64 familiar and **1/64 unseen**, with 2/64 on the swapped unseen banks. Transfer without enrollment failed to qualify. [All calibrated score distributions](evidence/qualification_v1_2/summary.json) · [Trial rows](evidence/qualification_v1_2/writer_predictions.jsonl)

**Native recall.** On each 64-stream keyed panel, correct-bank, swapped-bank, zero-bank and reset Qwen each achieved **2/64** with candidate restriction and **0/64** over the entire vocabulary. Intact Qwen achieved **58/64 restricted and 56/64 unrestricted** for familiar cues, and **62/64 restricted and 20/64 unrestricted** for unseen cues. Qwen could therefore produce cues from intact context on this task, while changing the incoming bank provided no observed exact-recall advantage. [Paired native comparisons](evidence/qualification_v1_2/RESULTS.md)

**Capacity.** A small standard-generator Zoology multi-query associative recall panel varied two or four facts, no added delay or two extra tokens, and 16 or 64 retained slots. All 16 packet capacity gates failed. Over 48 labeled positions each tested at both delays, both packet sizes gave **0/96** unrestricted hits. Intact Qwen yielded **37/96** and the exact prefix dictionary **96/96**. These observations bound claims about this configuration and leave maximum capacity undetermined. [Benchmark design and source parity](evidence/qualification_v1_2/INPUTS.md) · [Per-cell results](evidence/qualification_v1_2/CAPACITY_UTILITY.md)

**Ordinary-language behavior and cost.** On 16 short English sentences, the web recovered 15 of 48 teacher-forced target tokens, reset Qwen 20 and intact Qwen 21. Relative to intact Qwen the web increased mean NLL by 2.512 nats per token [1.871, 3.101] and took 1.523 times as long [1.475, 1.565]. Against reset Qwen the NLL increase was 0.583 [0.455, 0.717] and the time ratio 1.002 [0.961, 1.047]. The full carry consumed 512 KiB per stream versus 32 bytes for replaying four token IDs. This is a short teacher-forcing CPU comparison with shared process memory and an uncached intact baseline. The campaign's 30 passing and 79 failing component decisions left transferable packet recall, native transfer, capacity across the grid and practical utility blocked. [All gate decisions](evidence/qualification_v1_2/GATES.md) · [Trials, timing and limitations](evidence/qualification_v1_2/CAPACITY_UTILITY.md)

## 8. What can be read from the first write

Version 1.3.0 kept the Qwen checkpoint and adapter frozen. Two fresh matched panels each used 16 paired contexts, familiar cues and a separate alphabet of 32 previously untested IDs. Independent reference contexts supplied stage-specific readers. An original-grammar positive control on fresh distractors yielded **50/64** with correct banks, **0/64** swapped and **2/64** zero. The study measured the writer's causal input, its parallel value and address projections, selected slots and weights, the routed and capped matrices, the actual first bank and the actual final committed bank. [Published preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/847c4176e0a844e8391f1e3e7b3eac52ed8fd2b3) · [Per-stage symmetric margins, distances, balanced two-choice accuracy and controls](evidence/first_writer_v1_3/STAGES.md)

**The same deposit supported two very different exact-recall results.** The flattened and normalized slot-sum views each used independently calibrated templates on separate labeled contexts for every candidate. Numbers in the middle columns are own / swapped / zero 32-way hits out of 64. The last column is the paired change in balanced two-choice accuracy. Both gains passed in each replication. Pooled intervals preserve the two replication sizes.

| Keyed panel | Flattened deposit | Normalized sum of deposit rows | Two-choice gain, pp [95% interval] |
|---|---:|---:|---:|
| Familiar | 3 / 3 / 2 | 46 / 0 / 2 | 39.06 [31.25, 46.88] |
| Unseen | 9 / 2 / 2 | 61 / 0 / 2 | 32.81 [25.00, 40.63] |

For dense value $v$ and positive selected weight $w_j$, each active row is $w_j v/\max(1,w_j\lVert v\rVert)$. Its direction is unchanged by scalar capping. All 512 selected evaluation rows were saturated. The normalized slot sum reproduced the normalized dense value within $1.12\times10^{-8}$ per coordinate. The two independently calibrated readers made identical two-choice and 32-way decisions across the 128 streams. This algebra applies to an isolated write. With several writes, a slot can contain a mixture of directions. [Derivation and instrumentation checks](evidence/first_writer_v1_3/MEASUREMENT.md) · [Raw paired scores](evidence/first_writer_v1_3/writer_predictions.jsonl)

**Where the decline first appeared depended on the cue panel.** On familiar cues, the earliest replicated drops in the flattened-feature assay occurred at both parallel projections. Input-to-value declined by 28.13 and 21.88 points in A and B. Input-to-address declined by 25.00 and 15.63. Both projected representations still met the strong criterion. The selected mask, weights and routed matrix were the first representations that missed it on their respective paths. On unseen cues, the first replicated internal decline was from dense value to the uncapped routed matrix, by 21.88 [6.25, 37.50] and 31.25 [18.75, 43.75] points. All unseen stages still met strong two-choice discrimination, including the final bank. Neither domain showed a replicated decline attributable to the routed-to-capped comparison. The choice to sum, normalize before centering and recalibrate exposes a measurable identity signal in the first deposit. The study supplies no causal allocation among these reader choices. [All 53 decisions](evidence/first_writer_v1_3/GATES.md) · [Paired intervals and distributions](evidence/first_writer_v1_3/summary.json)

**Limit of the v1.3.0 measurement.** After four more writes the final flattened-bank reader selected **1/64** familiar cues and **11/64** unseen cues. Swapping produced **1/64** and **0/64**. That experiment left the fate of the initially recoverable direction after mixing unresolved. Labeled enrollment for every candidate, short contexts and one frozen fit restrict interpretation. The v1.2.0 failures for transferable recall without enrollment, native transfer, capacity and practical utility continue to define the evidence on those questions. [Full diagnostic and replay](evidence/first_writer_v1_3/RESULTS.md) · [v1.2.0 qualification](evidence/qualification_v1_2/RESULTS.md)

## 9. Retention through five writes and transport at the query

Version 1.4.0 used fresh familiar/unseen twin pairs, separate reference contexts and the same frozen Qwen checkpoint and adapter. The query was one token immediately following the reset of ordinary context. The 48 enrolled readers were calibrated on independent labeled examples of each candidate. A historical ridge applied to the original copy grammar recovered 48/64 familiar identities with correct banks, 0/64 swapped and 2/64 zero. Under the keyed grammar the normalized sum of the **first isolated deposit** recovered 55/64 familiar and 64/64 unseen cues. The final accumulated bank sustained the same level of discrimination. [Published preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/1cff9dd5fb73567ab72b2a13320d8c2ce86905f8) · [Stage margins and effect sizes](evidence/transport_v1_4/WRITE_TRACE.md)

| 32-way exact hits out of 64, with the correct bank | Familiar | Unseen |
|---|---:|---:|
| Accumulated bank after writes 1, 2, 3, 4 and 5 | 55, 56, 59, 57, 56 | 64, 64, 64, 64, 64 |
| First query-time read injection, enrolled reader | 16 | 23 |
| Post-read residual at splice 5, enrolled reader | 5 | 9 |
| Native vocabulary head restricted to candidates | 2 | 2 |

![Cue accuracy through storage and query, comparing correct and swapped banks.](evidence/transport_v1_4/retention.svg)

**The earliest replicated decline occurred from the committed bank to the first query read.** Balanced two-choice accuracy fell from 98.44% to 59.38% for familiar cues (paired decline 39.06 points, 95% interval 28.13–50.00), and from 100% to 78.13% for unseen cues (21.88 points, 14.06–31.25). The first unseen injection and its immediate residual still supported replicated discrimination. Familiar injection accuracy already missed the strong criterion. All five storage updates processed the same history, so later deposits could refresh the cue from the residual stream. Conditional on the actual later writes, the coefficient of the isolated first deposit was 0.06561 after write 5. Its causal share of correct recall remains unmeasured. [Paired controls](evidence/transport_v1_4/STATISTICS.md) · [Observed recurrence](evidence/transport_v1_4/WRITE_TRACE.md)

**Native causal effect.** Changing bank identity produced paired true-token logit changes of −0.00319 [−0.01016, 0.00262] for familiar cues and +0.00412 [−0.00351, 0.01177] for unseen cues. The unseen effect had a positive lower endpoint in replication A alone. The native head scored 2/64 restricted and 0/64 unrestricted per domain under all three bank interventions and after an untouched reset. Ordinary intact-context Qwen scored 53/64 restricted and 47/64 unrestricted on familiar cues, and 59/64 and 9/64 on unseen cues. Searching for any restricted cue hit across the three measured query layers gave the same detection rates as identical searches on shuffled labels. [Raw predictions and counterfactual logits](evidence/transport_v1_4/writer_predictions.jsonl) · [Fixed-position and search results](evidence/transport_v1_4/STATISTICS.md)

**Transport validation.** Inspired by Anthropic's Jacobian lens, the experiment fitted four residual perturbation directions per replication and site on separate reference streams. Two-center directional differences estimate transport into the actual final RMS-normalized representation, which is decoded with Qwen's unembedding. Each controlled comparison injects the own-minus-zero residual difference on the zero-bank trajectory at a fixed site (layer 7, 21 or 34). This separates a conditional residual effect from the natural change in the entire incoming bank. At primary layer 34 the pooled candidate-logit errors, normalized by the measured change, were **0.965 familiar and 1.168 unseen** with cosines **0.701 and 0.679**. Validation required error ≤0.50 and cosine ≥0.80 on reference holdout and evaluation in both replications. No site met those criteria. The ordinary and Jacobian lenses at layer 34 each yielded 2/64 restricted and zero unrestricted hits per domain. The data support bank retention and weakening at the first read. They leave the route into native cue-specific output unresolved. [Transport derivation](evidence/transport_v1_4/LENS.md) · [Measured approximation errors](evidence/transport_v1_4/FIDELITY.md) · [Anthropic's pinned reference code](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e)

## 10. Isolating the first query read

Version 1.5.0 measured the first read at layer 7 of the same frozen Qwen graft. Two independent panels contained a total of 64 familiar and 64 newly enrolled unseen cue streams. Each stage-specific reader used separate prototype and calibration contexts. The outcomes, stage order, replicate-specific decision thresholds and compute cap were public before scoring. The first-write slot-sum controls recovered 50/64 familiar and 64/64 unseen. The historical ridge on the original grammar recovered 35/64 correct, 0 swapped and 2 zero. [Preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/3f7142cea53e5c8f4490d772d01e97d0e0f47f4b) · [Study results](evidence/read_v1_5/RESULTS.md)

| Ordinary path at the fixed query | Familiar 32-way hits / 64 | Unseen 32-way hits / 64 |
|---|---:|---:|
| Committed bank | 56 | 59 |
| Bank after first query write | 56 | 59 |
| Dense attention mixture | 49 | 59 |
| Projected read, injected vector and post-addition residual | 10 at each stage | 16 at each stage |

The **first replicated decline in balanced two-choice accuracy was from the mixture to the read-output projection**. Accuracy fell from 100% to 51.56% familiar, a paired decline of 48.44 percentage points [40.63, 56.25]. It fell from 100% to 73.44% unseen, a decline of 26.56 points [18.75, 34.38]. Unseen post-projection discrimination remained above the registered strong threshold. With the balanced cue prior, the empirical mixture-to-projection Fano bound changed from 3.054 to 0.200 bits familiar and 4.241 to 0.488 bits unseen. These bounds depend on the enrolled decoder and the observed data. [Stage distributions, cross-entropies and interval estimates](evidence/read_v1_5/STATISTICS.md)

![Cue discrimination before and after each operation in the first read.](evidence/read_v1_5/read_channel.svg)

The query-time write adds the same deposit on the reciprocal lanes and scales their incoming bank difference by 0.9. For attention $A$ and updated bank $B$, the exact mixture difference $\Delta(AB)=\bar A\Delta B+\Delta A\bar B$ reconstructs the change under a bank swap. The maximum absolute coordinate discrepancy was $2.83\times10^{-10}$ at the mixture and $3.08\times10^{-9}$ after the projection. In familiar and unseen domains the output map respectively scaled the content-component norms by 0.773 and 0.737 and the routing-component norms by 4.569 and 4.503 (ratios of summed norms). The ratios for the full twin difference were 1.122 and 0.977. This locates a change in cue discrimination and relative contribution while leaving cue recoverability under other readers open. [Derivation](evidence/read_v1_5/MATH.md) · [Counterfactual geometry](evidence/read_v1_5/GEOMETRY.md)

**Intervention outcome.** Shared routing, uniform routing, labeled oracle routing, query-write bypass and projection bypass each failed the magnitude-matched rescue gate. The intact-history patch also failed it. The common injection norm was 0.03470, compared with about 0.163 for ordinary reads and 12.23 for intact-history patch vectors at natural size. All matched interventions, including matched ordinary, gave 2/64 exact hits per domain on the fixed external injection reader. All immediate own-bank interventions recovered zero unrestricted native cues. Ordinary unscaled native 32-way recall was 2/64 familiar and 3/64 unseen, compared with 2/64 each for swapped and zero. Keeping the complete ordinary language-model history yielded 52/64 and 4/64 unrestricted. The failure of the single-position intact patch limits causal inference about downstream accessibility. [Native scores and all gates](evidence/read_v1_5/RESULTS.md)

**Cue-free delay.** Across two neutral singleton chunks a frozen bank preserved exact predictions. Carrying ordinary writes through those chunks reduced the same reader's recall from 56/64 to 6/64 familiar and 59/64 to 4/64 unseen. This additional loss concerns retention with intervening updates. The immediate-query loss concerns readout from a still-discriminable bank. Earlier failures to establish longer-horizon transfer, capacity and practical utility remain in the record. [Raw delay rows and controls](evidence/read_v1_5/writer_predictions.jsonl)

## 11. Compute and relation to existing methods

Each local splice has an address map $D\to P$, a write-value map $D\to D$, a read-query map $D\to D$ and a read-output map $D\to D$. Five splices at $D=2048$, $P=64$ have $5(3D^2+DP)=63{,}569{,}920$ trainable weights. For batch size $B$ and chunk length $T$, dense projection and packet work scales as $O(BT(D^2+PD))$ per splice. This implementation materializes prefix banks of shape $B\times T\times P\times D$. Top-k limits the destinations of a write. Scoring and reads still span the slots. Section 7 reports measured short-sequence latency and persistent storage for the local implementation. Deployment throughput and optimized long-context cache costs remain unmeasured.

The unseen-cue experiment measured **512 KiB per saved packet bank** (64 by 2,048 float32 values). The complete eight-logical-CPU job took **786.515 seconds** and peaked at **20.24 GiB** of process working set. This includes checkpoint verification, a 4,068,474,880-byte normalized vocabulary table, enrolled reference construction and every control. These are whole-study costs. [Resource receipt](evidence/unseen_v1/resource.json) · [Stage timings](evidence/unseen_v1/timings.jsonl)

The matched diagnostic took **897.969 seconds**, including **239.933 seconds** for reference encoding and reader calibration. Peak process working set was **21.80 GiB** with eight logical CPUs. One stream still carried **512 KiB** of packet state. These costs include the two readers shared across domains, the familiar-only ridge, read-only interventions and contextual controls. [Diagnostic resource receipt](evidence/diagnostic_v1_1/resource.json) · [Stage timings](evidence/diagnostic_v1_1/timings.jsonl)

| Prior work | Mechanism and point of comparison |
|---|---|
| Recurrent Memory Transformer | Carries designated memory-token activations between segments. The local Qwen graft places its bank outside the token sequence and reads it at residual boundaries. [Bulatov et al.](https://arxiv.org/abs/2207.06881) |
| Compressive Transformer | Keeps recent activations and compresses older ones into a secondary memory for attention. The graft updates the same fixed slots at each splice. [Rae et al.](https://arxiv.org/abs/1911.05507) |
| Infini-attention | Combines masked local attention with long-term linear attention to a compressive memory within an attention block. The graft leaves the backbone attention modules intact and adds separate reads and writes. [Munkhdalai et al.](https://arxiv.org/abs/2404.07143) |
| Neural Turing Machines | Address an external matrix with learned read and erase/add write heads. The local bank uses global decay and sparse additive deposits. [Graves et al.](https://arxiv.org/abs/1410.5401) |
| Memorizing Transformers | Retrieve stored key/value pairs by approximate nearest-neighbor lookup. Here top-k selects write destinations, and the query reads across all slots. [Wu et al.](https://arxiv.org/abs/2203.08913) |

These comparisons describe design choices. No head-to-head evaluation of these methods was conducted. The evidence supports neither a priority claim nor a capability improvement.

## 12. Native read access and retention under two-fact storage

**What survived the projection.** Phase A replayed historical replication A on 32 familiar and 32 historically unseen single-fact streams. All candidate identities had independent labeled enrollment examples. The ordinary projected-vector reader scored 6/32 in each domain. A fixed truncated inverse followed by the pre-projection reader recovered 25/32 familiar and 31/32 historically unseen cues, reproducing the original mixture reader's winner on all 64 lanes, including its mistakes. Swapping the banks gave 0/32 in each domain. The v1.5 decline therefore depended on how the projected vector was read. The ordinary Qwen suffix recovered zero unrestricted cues on these streams. [Geometry, reconstruction errors and paired intervals](evidence/native_v1_6/PHASE_A_RESULTS.md)

**Which native interface was selected.** The base model and its original graft were frozen. Two first-query read interfaces each fitted 16 coefficients on eight single-fact twin contexts, using the same four updates. One started from the identity on the read mixture and the other from the historical projection. Eight disjoint selection contexts favored the identity-initialized interface by 0.21043 nats per target against the original. Its own-bank mean loss was 15.22750 nats, compared with 15.22221 for the swapped bank. All three systems had zero exact hits among 32 candidates and over the full vocabulary on those 16 lanes. The selection comparison included no untrained identity interface, so it cannot allocate the dev loss change between the identity initialization and the four training updates. [Objective, bases and selection](evidence/native_v1_6/READ_RESULTS.md)

**What the retention change preserved.** Phase C crossed both stored facts on two development twin contexts while holding future deposit proposals fixed. After 32 unrelated chunks, the gated writer's mean first- and second-fact contrast norms were 0.152 and 0.184. The ordinary writer's were below $4\times10^{-8}$ and the bank frozen before the second fact had zero second-fact contrast. In the sealed study, each policy instead generated its own later writes from its evolving state. Across 12 twin contexts, the ordinary mean bank distance fell from 0.357 at commit to $1.83\times10^{-7}$ after 32 unrelated chunks. The gated mean fell from 0.357 to 0.246. Distance measures how much states differ. Recovering a fact also requires identifying its cue under the matching key. [Retention measurements and controls](evidence/native_v1_6/NATIVE_RETENTION.md) · [Trace equations](evidence/native_v1_6/RETENTION_MATH.md)

**Sealed native qualification.** Each of two independent panels supplied six twin contexts, two lanes per twin and two stored facts per lane. The resulting 48 key queries used fresh cue identities, ordinary context resets and the actual full Qwen head. Both cue identities and the two-fact format changed from single-fact fitting. The selected interface received no candidate labels at inference. Candidate restriction was applied to the saved native logits. [Protocol and fixed gates](evidence/native_v1_6/PROTOCOL.md) · [All 2,688 paired-condition rows](evidence/native_v1_6/qualification/qualification_predictions.jsonl)

| Query path | 32-way hits out of 48 | Unrestricted hits out of 48 |
|---|---:|---:|
| Immediate, selected read and gated writes, own bank | 2 | 0 |
| Same queries, swapped bank | 2 | 0 |
| Same queries, zero or reset-to-initial bank, each | 0 | 0 |
| Untouched Qwen, reset query | 0 | 0 |
| Untouched Qwen, intact two-fact history | 40 | 1 |
| After 32 unrelated chunks, selected read and gated writes, own / swapped | 1 / 1 | 0 / 0 |
| After 32 chunks ending in a competing fact, same path, own / swapped | 1 / 1 | 0 / 0 |

Immediately after storage, the selected read with gated writes had a symmetric native cue margin of −0.00743 logits (paired 95% interval −0.03685 to +0.02287). Each fact had 1/24 candidate hits with either own or swapped banks. At 32 chunks the own and swapped banks each had 0/24 for the first fact and 1/24 for the second in both delay conditions. In replication B, the long-delay margin favored the twin foil under both endings, with both pointwise intervals below zero. Replication A did not reproduce that preference. No packet arm produced an unrestricted hit anywhere on the tested grid. Twelve native transfer, read repair and retention gates failed across the two replications. Intact-context comparisons covered every immediate query and one twin context per replication at each delayed endpoint. [Full results and uncertainty](evidence/native_v1_6/RESULTS.md) · [Native controls and raw trials](evidence/native_v1_6/qualification/context_controls.jsonl)

On eight held-out authored sentences, the selected interface increased mean next-token loss against untouched Qwen by 0.05695 nats with intact context (95% interval 0.02586 to 0.08906) and changed it by −0.00454 nats after a suffix reset (−0.02927 to +0.01678). Both means passed the preregistered 0.25-nat excess-loss limit. This small English panel measures a bounded preservation criterion. Two sequential workers took 470.110 and 1,609.172 seconds, with peak process working sets of 16.415 and 17.093 GiB. Each stream still required 512 KiB of persistent packet state. [Cost and scope](evidence/native_v1_6/RESOURCES.md) · [Statistical replay](evidence/native_v1_6/REVIEW_REPLAY.md)

## 13. Does a packet bind the right value to its key?

Earlier single-cue decoders could recognize a value from a bank without identifying the key that selected it. Version 1.7.0 crossed two assignments of the same values, $A=(k_1\to v_1,k_2\to v_2)$ and $C=(k_1\to v_2,k_2\to v_1)$. Let $m(B,q)$ be the log probability of $v_1$ minus the log probability of $v_2$ at the same native query. The interaction

$$
D=\tfrac14\big[m(B_A,q_1)-m(B_C,q_1)-m(B_A,q_2)+m(B_C,q_2)\big]
$$

cancels an additive preference attributable solely to the bank or solely to the query. For an ideal outer-product memory the bank difference is $(k_1-k_2)(v_1-v_2)^\top$. Reading it at $k_1$ with unit addresses gives $(1-k_1^\top k_2)(v_1-v_2)$. Orthogonal keys preserve the full contrast in this control. Identical keys cancel it. The native experiments used word prompts with disjoint development and qualification identities, key/value assignments and context families. [Mathematical definitions](evidence/binding_v1_7/MATH.md) · [Task design and denominators](evidence/binding_v1_7/PANELS.md)

**Historical crossed audit.** The frozen historical graft was measured independently of candidate training. The first writer input reader scored **50% two-choice and 2/16 among 32 candidates in each replication**. Both paired intervals for its crossed interaction included zero. None of 45 measured stage readers per replication met all the binding criteria. Historical native 32-way recall was 1/16 with own or swapped banks in A and 0/16 with either bank in B. All four unrestricted counts were zero. Giving a diagnostic both values without their assignment yielded 8/16 candidate hits and zero interaction in each panel. Two privileged controls given the values and a shared write/read address assignment, one orthogonal and one consistently randomized, each scored 16/16 in both panels and passed. The independently randomized read/write control failed. These results show sensitivity of the test to a known association. They leave open whether a more sensitive reader could recover an association from the actual hidden states. [Stage estimates and controls](evidence/binding_v1_7/PHASE_A_RESULTS.md)

**Changing the writer and the read.** The study compared historical writes, a novelty gate, an unkeyed recurrent baseline and a sparse directional writer, all with 512 KiB of persistent state per stream. At a unit address $k$, the directional update adds $0.1 k(v-B^\top k)^\top$ before row capping. Before that cap, addressed error contracts by a factor of 0.9 and the displacement at another address is proportional to its inner product with $k$. Across 60 sampled site/input combinations for the three delta configurations on development data, the cap changed none of these updates. The maximum error in the predicted contraction was $5.69\times10^{-8}$. First-site maximum address coherence over four development contexts was 0.760 for the fixed delta writer, 0.990 for the trained writer and 0.933 for the jointly trained writer/read. The algebra alone supplies no native-output gate. [Bridge and writer derivation](evidence/binding_v1_7/BRIDGE.md) · [Development geometry and objectives](evidence/binding_v1_7/DEV_RESULTS.md)

The projection-only, writer-only and combined variants each fitted 16 coefficients with the same two updates and native loss. Historical Qwen and graft weights remained frozen. On a separate eight-query single-fact development panel, all seven variants had zero candidate and unrestricted hits with both own and exchanged banks. The projection-only fit narrowly won the registered full-vocabulary loss comparison, lowering mean loss by 0.00002014 nats per target against the historical read. Its correct-bank cue margin was negative. The immediate development gate failed. Held-out native comparisons across all seven configurations stayed at the single-fact tier, with projection only as the registered primary interface. The historical crossed audit proceeded independently. [Prescoring protocol](evidence/binding_v1_7/PROTOCOL.md) · [Development selection](evidence/binding_v1_7/development/selection.json)

| Immediate held-out query path | A, 32-way / full hits | B, 32-way / full hits |
|---|---:|---:|
| Untouched Qwen, intact single fact | 8 / 8 of 8 | 8 / 8 of 8 |
| Untouched Qwen, query alone | 0 / 0 of 8 | 0 / 0 of 8 |
| Selected interface, own or donor bank, each | 0 / 0 of 8 | 0 / 0 of 8 |
| Selected interface, zero or reset-to-initial bank, each | 0 / 0 of 8 | 0 / 0 of 8 |
| Donor bank with recipient first-read injection restored | 0 / 0 of 8 | 0 / 0 of 8 |
| Untouched Qwen, intact crossed facts | 10 / 10 of 16 | 4 / 4 of 16 |

Each single-fact panel has four contexts with two reciprocal assignments. The selected and historical readers produced the same unrestricted winner on all 16 matched own-bank queries. The observed own-minus-donor preference had the wrong sign in both panels, which blocked the proposed mediation claim even though restoring the recipient injection was measured. Intact unrestricted crossed competence was only 2/16 on development and fell below 80% in both held-out panels. The selected native interface has no held-out estimate of crossed interaction, delay retention or competing-fact interference. The historical crossed audit above has a separate endpoint. In the postselection single-value edit diagnostic, none of the unchanged answers was initially correct, so a conditional collateral break rate could not be estimated. [Native counterfactuals and edits](evidence/binding_v1_7/NATIVE_RESULTS.md)

On eight held-out ordinary sentences, the selected interface changed mean target loss against untouched Qwen by +0.05905 nats with the intact prompt (95% interval +0.02947 to +0.08989) and −0.00604 nats after a suffix reset (−0.03759 to +0.01846). Both means passed the 0.25-nat preservation threshold. Three sequential CPU workers used a combined 1,535.547 seconds and peaked at 14.442 GiB per process. The registered native decision ledger records **7 passes, 8 failures and 82 blocked decisions**. Development and held-out identities are disjoint, but four context families per panel, one fitting seed and two updates per trained variant limit generalization. [Resource measurements](evidence/binding_v1_7/RESOURCES.md) · [Verified scores, intervals and decisions](evidence/binding_v1_7/summary.json)

## Study status and provenance

This revision preserves the archive audit and all earlier qualification results. The v1.4 and v1.5 studies showed accessible identity after storage in a single-fact grammar. The v1.6 inverse established that an external enrolled reader could recover the historical mixture decisions after projection. The historical failures on transfer without enrollment, native recall, capacity and utility still stand. Full model replay requires the pinned local assets. Independent numerical replay uses the public synthetic observations. [Study record](STUDY_REVIEW.md) · [Historical qualification](evidence/qualification_v1_2/RESULTS.md) · [v1.6 replay](evidence/native_v1_6/REVIEW_REPLAY.md) · [Current replay](evidence/binding_v1_7/REVIEW_REPLAY.md)

**Historical review checkpoint · v1.6.0 HOLD.** The first unresolved functional step is keyed access to the newly stored cues through the native path, already at the immediate reset query. The two-fact experiment did not independently decode each fact at commit, so it cannot distinguish weak key–value binding at storage, retrieval of the wrong value, and failure to express the retrieved cue at the vocabulary head. A proposed next diagnostic would measure both fact identities from the same immediate banks and compare native responses to key and bank swaps, including an untrained identity read on the same inputs. Further work and merge await human review. [Qualification decision and claim boundaries](evidence/native_v1_6/RESULTS.md)

**Human review checkpoint · v1.7.0 HOLD.** Intact Qwen demonstrated that it could produce the one-fact answers. After an ordinary context reset, none of those answers was recovered by the selected native packet path, even with candidate restriction. The historical crossed measurement already fell short at its earliest reader, on the first writer input. These data establish neither destruction of the association at that site nor a later read-specific cause. A useful next discrimination would first establish sensitivity to crossed assignments on known-positive ordinary Qwen representations from an intact-competent two-fact grammar, then apply that fixed measurement to the corresponding storage and read stages. Any further study or merge requires human review. [Current qualification decision](evidence/binding_v1_7/RESULTS.md) · [Reproduction instructions](evidence/binding_v1_7/REVIEW_REPLAY.md)

**Human review checkpoint · v1.8.0 HOLD.** Intact single-fact competence and the final-residual wiring check both passed. The layer-40 post-MLP swap also restored the donor answer and remains an oracle. No splice terminal passed the preregistered causal rule, so the packet-to-native bridge was not trained and sealed panels A and B were not scored. Two measurable early splice probes and a working output swap are different facts. The carried bank still produced no development hit. Crossed intact competence stayed below 80%, so crossed claims stay blocked. Merge awaits human review. [v1.8 development result](research/observability-v1-8/RESULTS.md) · [Replay command](research/observability-v1-8/REPLAY.md)

**Human review checkpoint · v1.9.0 HOLD.** Both the L40 answer-position transplant and the entire L34 donor sequence restored the actual word in all 72 trials. At L7 the single answer-position transplant recovered 0/24 single-fact and 0/40 observed crossed answers. The diagnostic worker closed inside its one-hour CPU-workstation budget with eight crossed trials at this site unmeasured. The higher query-local and joint interventions and the separate history-only comparison remained incomplete or unstarted. Nonadditivity could not be estimated. The first unresolved prerequisite is a sufficiently small causal teacher interface, and this incomplete comparison cannot establish its absence. Bridge training, retention and both sealed panels remain blocked at human review. [Stage-level evidence](research/causal-v1-9/CAUSAL_RESULTS.md) · [Decision, resources and next test](research/causal-v1-9/RESULTS.md)

The original paper records James Jackson's account that a remote-viewing session inspired the six-boundary geometry. That account documents the author's design history. The measurements above come from the synthetic experiments. This technical revision and evidence audit were prepared with AI assistance. [Original paper](https://github.com/jacksonjp0311-gif/interior-web-transformer/blob/c98192c45fce11d4e1b6ab2a745c402e52a9e389/WHITEPAPER.md)
