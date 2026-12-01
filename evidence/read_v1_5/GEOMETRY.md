# First-read geometry on the sealed twin streams

The first readout decline meeting the registered two-choice criterion occurs between the weighted packet mixture and its frozen output projection in both domains and replications. The mixture reader selected the correct cue on all 128 immediate-query lanes. The projected reader selected it on 33/64 familiar and 47/64 unseen lanes. Mean donor separation remained comparable in Euclidean norm through the projection. The projection treated the content and routing parts of that separation quite differently. [Raw measurements](writer_predictions.jsonl) · [Decision rules and votes](GATES.md)

## Which differences survive projection?

Each twin pair shares its query, distractors and first pre-read residual. With updated slot banks $B_a,B_b$ and dense attention vectors $α_a,α_b$, the difference in mixtures is the sum of the content term $C$ and routing term $R$. Here $C$ uses the average attention on the bank difference. $R$ uses the attention difference on the average bank. The same identity holds after the bias-free output projection. A positive cross-dot means that the two terms reinforce the squared magnitude of their sum. A positive triangle-inequality gap can also arise when the terms point in different directions with a positive cross-dot. [Derivation](MATH.md)

| Own minus donor, pooled | Familiar estimate [95% CI] | Unseen estimate [95% CI] |
|---|---:|---:|
| Routing norm / content norm, mixture | 0.105 [0.088, 0.123] | 0.077 [0.063, 0.092] |
| Routing norm / content norm, projected | 0.619 [0.516, 0.714] | 0.469 [0.376, 0.559] |
| Projected / mixture norm, content term alone | 0.773 [0.713, 0.836] | 0.737 [0.676, 0.807] |
| Projected / mixture norm, routing term alone | 4.569 [4.193, 4.838] | 4.503 [4.121, 4.777] |
| Projected / mixture norm, complete donor contrast | 1.122 [0.967, 1.285] | 0.977 [0.844, 1.119] |
| Norm-weighted content–routing cosine, mixture | 0.148 [0.130, 0.165] | 0.180 [0.157, 0.203] |
| Norm-weighted content–routing cosine, projected | 0.702 [0.618, 0.757] | 0.677 [0.567, 0.751] |
| Triangle gap / summed norms, mixture | 0.075 [0.066, 0.084] | 0.055 [0.046, 0.064] |
| Triangle gap / summed norms, projected | 0.083 [0.068, 0.101] | 0.082 [0.066, 0.101] |

All 64 distinct donor pairs had a positive content–routing cross-dot before projection. After projection it remained positive in 29/32 familiar and 30/32 unseen pairs. These observations weigh against systematic destructive cancellation between the two terms. The signs concern vector magnitude. Cue ranking can still worsen when the map changes the relative magnitude of directions.

Using a literal zero incoming bank gives a different result. The mean norm of the projected own-minus-zero contrast was 0.1290 familiar and 0.1286 unseen, compared with 0.000863 and 0.001187 for own minus donor. The projected/mixture norm ratios for own minus zero were 5.348 [5.347, 5.349] and 5.345 [5.344, 5.346]. These contrasts include the difference between carrying an entire stored stream and starting empty. The actual query-time write also occurs on the zero path. Large responses to inserting a bank offer little guidance about which bank identity will win. [Per-replication geometry](STATISTICS.md)

## Cue directions and reader sensitivity

The enrolled readers use independently centered reference features and scaled cosine scores. Projecting the mixtures lowered two-choice accuracy by 46.875 [31.25, 62.5] and 50 [50, 50] percentage points in familiar A/B, and by 34.375 [21.875, 43.75] and 18.75 [6.25, 31.25] points in unseen A/B. The degenerate familiar-B interval reflects the same pair-level decline in every sampled context. The projected reader retained some discrimination, particularly for the enrolled unseen identities. The corresponding pooled 32-way counts fell from 49 to 10 correct among 64 familiar lanes and from 59 to 16 among 64 unseen lanes. The cast and residual addition preserved those winners and the two-choice results. On the familiar panel the 32-way reader had already fallen from 56/64 on the updated bank to 49/64 on the mixture. Localization therefore depends on the endpoint. [Complete stage results](STATISTICS.md)

| Own-minus-donor linear cue-direction score, pooled | Familiar [95% CI] | Unseen [95% CI] |
|---|---:|---:|
| Mixture-space content term | 0.003521 [0.003204, 0.003834] | 0.006181 [0.005768, 0.006602] |
| Mixture-space routing term | 0.000022 [−0.000009, 0.000057] | 0.000073 [0.000047, 0.000102] |
| Projected-space content term | 0.000331 [0.000214, 0.000451] | 0.001144 [0.000869, 0.001435] |
| Projected-space routing term | −0.000005 [−0.000152, 0.000151] | 0.000196 [−0.000075, 0.000477] |

Each row applies half the scaled true-minus-foil reference direction to the term before normalizing the observation. The two linear terms add within a space. The two spaces have distinct reference templates and dispersion units. Content provides the larger mean signed contribution within each space. The broad projected routing intervals include either sign in the cue direction despite positive content–routing alignment on average.

With one shared mixture reader, holding each twin pair's attention at its midpoint gave content-view two-choice accuracy of 64/64 in both domains. Holding the bank at its twin midpoint gave routing-view accuracies of 32/64 familiar and 34/64 unseen. Both constructed features use both twins. In particular, their absolute 32-way results may include identity information from the shared pair. On a different intervention, injecting the mixture directly used the ordinary injected-space reader, whose references came from projected vectors. This bypass yielded only 32/64 two-choice in each domain at both scales. Its failure is compatible with a mismatch of reference coordinates. The ordinary frozen suffix also produced zero unrestricted hits across all 128 lanes of the raw identity bypass. No replacement met the registered native rescue criteria. The study leaves information accessible to different readers and behavior under other queries unresolved. [Interventions](GATES.md)

## Query-time routing and numerical checks

- Every recipient, donor and zero incoming bank selected write slots 35, 14, 48 and 1 in that order. Among the 128 ordinary recipient reads, all 64 attention probabilities were positive, ranging from 0.0154533 to 0.0175968. Uniform attention is 0.015625. Recomputing the softmax from the 384 archived arm-level routing arrays gave a maximum absolute error of $4.44\times10^{-9}$ or less. Despite near-uniformity, the mean donor Jensen–Shannon divergence was positive at $1.457\times10^{-5}$ nats familiar and $1.983\times10^{-5}$ nats unseen.
- The donor pre-read residuals matched exactly. Query-time recurrence and projection-to-cast differences had zero recorded coordinate error. Across donor pairs the maximum absolute difference between the measured updated-bank separation norm and 0.9 times the incoming separation norm was $1.01\times10^{-8}$ or less. The separately computed singleton zero baseline differed from the batched recipient prefix by up to $5.25\times10^{-6}$ per coordinate, which the residual decomposition includes.
- Across donor/zero contrasts the largest absolute coordinate reconstruction errors were $2.83\times10^{-10}$ in the mixture, $3.08\times10^{-9}$ after projection and $4.48\times10^{-7}$ after residual addition. The two explicit different-batch donor logit replays differed by $3.95\times10^{-5}$ (A) and $6.82\times10^{-5}$ (B) at their worst vocabulary coordinate.
- Norm-matched nonzero injections targeted the same zero-path ordinary norm, 0.0346981. The maximum relative norm error was $3.41\times10^{-8}$ or less. Zero directions remained zero in 377/2,688 matched lane/arm/intervention records, all on the zero arm (121 oracle, 128 query-write bypass, 128 intact patch). The archive supports recomputation of routing weights and scalar closure checks. Full per-coordinate hidden and packet vectors require local model replay. [Numerical receipts](geometry_verification.json) · [Archive checker](geometry_checks.py)

## Intervening writes

At delay zero the bank reader achieved 64/64 two-choice in each domain. After two neutral singleton chunks with bank updates, it scored 34/64 familiar and 40/64 unseen. The paired losses were 46.875 [42.188, 50] and 37.5 [29.688, 43.75] percentage points. Exact 32-way accuracy fell from 56 to 6 correct familiar, and 59 to 4 correct unseen. Frozen-bank controls kept all 128 banks byte-identical and matched the complete no-delay vocabulary logits exactly. Both delay arms cleared ordinary context between chunks. The registered reader used its original no-delay enrollment throughout. The updating intervention establishes that the two chunks' state changes reduced accessibility to this reader. It leaves cue destruction, decay and rotation away from the enrolled reference frame unresolved.

All intervals shown are pointwise paired whole-context percentile intervals from 20,000 resamples, seed 150511, conditional on the frozen checkpoint, 32-candidate alphabets and references. Within each replication the 16 context clusters retain both twins and both domains. Pooled draws resample A and B separately and weight them equally. Membership in an unseen alphabet still entailed labeled enrollment. The 64 keyed pairs supply the geometry measurements; the separate original-grammar positive-control cases are excluded here. [Statistical definitions](ANALYSIS.md) · [Reproduction](REPLAY.md)
