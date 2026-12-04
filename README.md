# Interior Web Transformer

**James Paul Jackson · v3.3.0 · HOLD at human review**

Can a frozen transformer revise numerical knowledge after its text context resets and still preserve ordinary language? This repository publishes the code, preregistrations and raw evidence from that investigation.

## What changed in v3.3

We fitted a small linear map to successful intact Qwen representations. Its selected read direction improved held-out representation error. It also lost 880 exact answers against the raw direction at the same intervention magnitude.

| Fresh marked records | Matched raw | Aligned tangent | Shuffled tangent |
|---|---:|---:|---:|
| Exact sequences /1,632 | 1,630 | 750 | 140 |
| Ordered sequences /328 | 317 | 161 | 15 |
| Forced excess loss, range of means in nats | 1.563–4.210 | 0.894–3.101 | 0.307–1.560 |

**The first measured failure was native expression.** On all 882 first errors, the active bank ranked the right token first and the matched raw direction produced it. All six readers preserved automatic prose loss and failed the 0.25-nat forced gate. The primary observations repeat 24 independent synthetic contexts. Broader and second-backbone tests remain blocked.

[White paper](WHITEPAPER.md) · [Results](research/alignment-v3-3/RESULTS.md) · [Decision ledger](research/alignment-v3-3/QUALIFICATION.md) · [Protocol](research/alignment-v3-3/PREREGISTRATION.md) · [Mathematics](research/alignment-v3-3/MATH.md)

[Data split](research/alignment-v3-3/DATA.md) · [Implementation](research/alignment-v3-3/alignment33.py) · [Raw evidence](research/alignment-v3-3/results/seal/) · [Costs and hashes](research/alignment-v3-3/COSTS.md) · [Reproduction](research/alignment-v3-3/REPLAY.md)

### Verify from a full clone

Python and NumPy suffice for the portable checks. Native replay requires local frozen assets.

```sh
python -B research/alignment-v3-3/replay33.py --history
python -B research/alignment-v3-3/ledger33.py --check
python -B research/alignment-v3-3/contrast33.py --check
```

## v3.2 historical review

Use commit `4709b4d36c80fa2f12230c9d72059d335ccb1afb` in a separate checkout for the following historical Git checks.

**James Paul Jackson · v3.2.0 · HOLD at human review**

Interior Web Transformer studies bounded numerical memory for a frozen transformer after a genuine context reset. This release tests whether stored information can influence native generation enough for recall while limiting the cost of a misplaced read.

### What v3.2 established

The new stopping rule used existing address membership. It ended **328/328** fresh ordered-load answers at the intended length. **282/328** sequences were entirely correct. The selected reader fell short on expression and forced preservation.

| Same fresh synthetic queries | v2.6 B_gate | v3.0 | v3.2 contrast |
|---|---:|---:|---:|
| Primary native exact | 1,632/1,632 | 1,050/1,632 | 1,477/1,632 |
| Automatic ordinary-language loss change | 0 | 0 | 0 |
| Forced mean excess NLL across strata | 71.67–80.71 | 1.02–3.67 | 3.61–8.67 |

The 1,632 observations repeat 24 independent contexts. Every reader exceeded the 0.25-nat forced ceiling. The probability mixture was an offline mathematical reference only. Broader qualification and second-backbone testing remain blocked.

[Results](research/influence-v3-2/RESULTS.md) · [White paper](WHITEPAPER.md) · [Probability limits](research/influence-v3-2/FRONTIER.md) · [Native policies](research/influence-v3-2/MATH.md) · [Stopping](research/influence-v3-2/STOP.md) · [Decision ledger](research/influence-v3-2/QUALIFICATION.md)

[Preregistration](research/influence-v3-2/PREREGISTRATION.md) · [Fresh panels](research/influence-v3-2/DATA.md) · [Raw evidence](research/influence-v3-2/results/seal/) · [Costs and hashes](research/influence-v3-2/COSTS.md) · [Reproduction](research/influence-v3-2/REPLAY.md)

### Verify without private weights

Run with Python and NumPy from a full review-branch clone.

```sh
python -B research/influence-v3-2/replay32.py --history
python -B research/influence-v3-2/ledger32.py --check
```

## v3.1 historical review

Use commit `83afc3e9d2f7e524f5d8949504c82f20113f5798` in a separate checkout for the following historical Git checks.

**James Paul Jackson · v3.1.0 · HOLD at human review**

Interior Web Transformer tests whether a frozen language model can answer from a bounded numerical state after its text context resets. The current interface stores up to 61 ordered token slots, revises bindings and suppresses stale reads. This study compares two frozen readers on the same states.

### What the comparison established

All **344 archived first-token failures** had an active route and a correct raw read. The applied strength was too low to beat the strongest competing output. Raising it within the existing cap recovered those first tokens in an offline diagnostic.

| Fresh marked records | v2.6 B_gate | v3.0 controller |
|---|---:|---:|
| Exact positive answers | 1,632/1,632 | 1,184/1,632 |
| Automatic ordinary-language loss change | 0 | 0 |
| Forced mean excess loss across strata | 69.25–78.68 nats | 2.08–2.41 nats |
| Complete Stage 1 | HOLD | HOLD |

The 1,632 answers repeat 24 independent contexts under two assignments, related questions and two frozen seeds. The loss ceiling applies to the upper confidence limit, at 0.25 nats. Both readers exceeded it in every stratum. Neither qualifies for broader use.

[Results](research/readout-v3-1/RESULTS.md) · [White paper](WHITEPAPER.md) · [Math](research/readout-v3-1/MATH.md) · [Decision ledger](research/readout-v3-1/QUALIFICATION.md) · [Preregistration](research/readout-v3-1/PREREGISTRATION.md) · [Data](research/readout-v3-1/DATA.md) · [Raw evidence](research/readout-v3-1/results/seal/) · [Costs and hashes](research/readout-v3-1/COSTS.md) · [Reproduction](research/readout-v3-1/REPLAY.md)

### Verify the current evidence

Use Python and NumPy from a full review-branch clone.

```sh
python -B research/readout-v3-1/replay31.py --history
python -B research/readout-v3-1/ledger31.py --check
```

## v3.0 historical review

Run that version’s history check in a separate checkout at `a1fcfc1057184acac2755b3defed006fdf2402e8`.

**James Paul Jackson** · **v3.0 qualification · HOLD**

Interior Web Transformer studies whether a frozen language model can use a bounded numerical memory after its text context has been reset. The current system stores up to 61 ordered token slots, replaces whole bindings and suppresses stale answers after rejected updates.

### What worked and where it failed

On fresh synthetic records the raw numerical read recovered **1,632/1,632** positive primary sequences. The final native output recovered **1,288/1,632**. All 344 errors began on the first token after the read was added to the ordinary residual. All 48 malformed updates blocked stale access. Forcing unrelated reads into ordinary prompts still exceeded the language-loss threshold.

On the same historical primary questions, native exact recall declined from 1,629/1,632 in v2.6 to 1,092/1,632. This regression, the fresh failures and the earlier startup interruption are preserved. Stage 1 failed. The sentence, restart, practical comparison and second-backbone stages stayed closed.

| Start here | Contents |
|---|---|
| [Study results](research/qualification-v3-0/RESULTS.md) · [Decision ledger](research/qualification-v3-0/QUALIFICATION.md) | Measured outcomes, paired uncertainty and failures |
| [White paper](WHITEPAPER.md) · [Architecture diagram](research/qualification-v3-0/ARCHITECTURE.md) | Model boundary, transaction and residual math |
| [Preregistration](research/qualification-v3-0/PREREGISTRATION.md) · [Data](research/qualification-v3-0/DATA.md) | Frozen splits, controls and advancement criteria |
| [Reproduction](research/qualification-v3-0/REPLAY.md) · [Costs](research/qualification-v3-0/COSTS.md) | Portable verification, local assets and resource limits |
| [Raw evidence](research/qualification-v3-0/results/resume/) · [Hashes](research/qualification-v3-0/evidence_sha256.json) | Predictions, interventions and provenance |

### Verify without model weights

Use Python 3.11+ and NumPy from the repository root.

```sh
python -B research/qualification-v3-0/replay30.py --history
python -B research/qualification-v3-0/ledger30.py
```

The 515,684-byte stream and frozen 35B Q4 backbone were assessed on controlled token grammars. Results do not establish general memory, model portability or compression. This review branch awaits a human decision.

## v2.6 review

**v2.6.0 · HOLD at human review.** On matched conflicting writes, the active numerical bank returned the latest value on **96/96** unrestricted queries after reset. Frozen v2.5 returned it on 32/96. Holding every chunk fixed and reversing only write order gave 96/96 versus 33/96. The new bank retained 959/960 unchanged answers across the primary tasks. These measurements reuse 24 base contexts under two frozen seeds.

Ordinary prompts bypassed memory cleanly. Forcing unrelated memory into the same residuals increased mean target loss by 59.91–71.92 nats across panels and seeds, failing the registered 0.25-nat ceiling. The system also returned stale answers after rejected replacement inputs. The 515,636-byte bank holds at most 61 ordered token slots. It uses a frozen model and no historical text at READ. This release is limited to marked synthetic records.

[Results](research/mutable-v2-6/RESULTS.md) · [Decision ledger](research/mutable-v2-6/QUALIFICATION.md) · [Preregistration](research/mutable-v2-6/PREREGISTRATION.md) · [Math and byte budget](research/mutable-v2-6/MATH.md) · [Evidence and replay](research/mutable-v2-6/REPLAY.md) · [White paper](WHITEPAPER.md)

## v2.5 review

**v2.5.0 · PARTIAL.** Shared ordinal addresses produced 9,216/9,216 exact native sequences after a context reset across 24 repeated twin groups, with zero exact hits from swapped or empty banks. The one-to-four-token synthetic records varied key position, value position and wording independently. The selected system passed every primary gate and failed selective replacement on the fresh challenge. It recalled the new value on **11/32** changed-key queries while preserving the other key on **32/32**. [Study](research/ordered-v2-5/RESULTS.md) · [White paper](WHITEPAPER.md)

The frozen Qwen backbone carries no history between chunks. The packed numerical state occupies 515,964 bytes. A query-local cursor advances from actual generated tokens. This result is specific to the tested field grammar. It establishes neither unrestricted semantic memory nor a compression advantage. [Protocol](research/ordered-v2-5/PREREGISTRATION.md) · [Paired controls](research/ordered-v2-5/QUALIFICATION.md) · [Revision limit](research/ordered-v2-5/REVISION.md) · [Raw evidence and checks](research/ordered-v2-5/RELEASE_CHECKS.md) · [Replay](research/ordered-v2-5/REPLAY.md)

## v2.4 review

**v2.4.0 · PARTIAL at human review.** With a fixed one-token value position, the selected system gave 4,032/4,032 correct native answers after reset. The inherited system gave 2,211/4,032 on identical streams. Swapped and empty banks each gave zero. These are repeated measurements on 48 twin groups and 96 new answer tokens. Both required extensions failed. Varied wording and positions gave 32/64, and free-running two-token generation gave 0/64. [What changed and where it failed](research/alignment-v2-4/RESULTS.md) · [White paper](WHITEPAPER.md)

The simplest successful encoder stored a normalized frozen output row when the word appeared in the input. The learned confidence gate preserved ordinary-language performance within the small registered test. The result is limited to structured synthetic recall. No general semantic-memory or compression claim follows. [Protocol](research/alignment-v2-4/PREREGISTRATION.md) · [Paired results](research/alignment-v2-4/QUALIFICATION.md) · [Geometry](research/alignment-v2-4/GEOMETRY_RESULTS.md) · [Resources](research/alignment-v2-4/COSTS.md) · [Replay](research/alignment-v2-4/REPLAY.md)

## Previous review

**v2.3.0 · HOLD at human review.** On fresh crossed one-token facts, the selected reader and the original v2.2 reader both gave 181/384 correct unrestricted answers immediately after storage. Both answered the two keys correctly in 44/192 assignments. The same v2.3 logits chose the right word from 32 candidates on 382/384 questions. Swapping or zeroing the bank yielded 0/384 unrestricted hits. The two fitted seeds share questions within each panel. [Results](research/reliable-v2-3/RESULTS.md) · [Full qualification and paired intervals](research/reliable-v2-3/QUALIFICATION.md)

On eight monitoring contexts, an answer-informed solver found a one-logit native win on every question at width 32 for each seed. The label-free controllers missed reachable answers on those same questions. Immediate native expression remains the first observed failure. The absolute accuracy and joint binding gates blocked the grammar extension and releases v2.4 and v3.0. [Geometry](research/reliable-v2-3/GEOMETRY_RESULTS.md) · [Costs](research/reliable-v2-3/COSTS.md) · [Reproduce the study](research/reliable-v2-3/REPLAY.md) · [White paper](WHITEPAPER.md)

## Earlier releases

**v2.2.0 · HOLD at human review.** Changing only how frozen Qwen reads its existing 523,280-byte memory improved exact answers on unseen one-token facts after a true context reset. On two fresh panels and two fitted seeds, immediate crossed recall reached **56–64/96**, compared with **36–39/96** for v2.1 on the same questions. After 32 competing writes it reached **57–65/96**, compared with **35–38/96**. All four delayed paired intervals favored the trained readout. [Results](research/expression-v2-2/RESULTS.md) · [Paired comparisons](research/expression-v2-2/QUALIFICATION.md)

The first missed gate was immediate unrestricted accuracy. The selected readout answered both keys correctly in **14–20/48** assignments per panel and seed. When scored among the 32 candidates, the same logits answered both in **40–45/48**. At both immediate and 32-competing crossed retrieval, every unrestricted miss went to a word outside the candidate set. The four ordinary-language comparisons passed their registered tolerance. The grammar and two-token extension received zero trials. [Development geometry](research/expression-v2-2/GEOMETRY_RESULTS.md) · [Measured costs](research/expression-v2-2/COSTS.md) · [Replay](research/expression-v2-2/REPLAY.md)

**v2.1.0 · HOLD at human review.** After a context reset and 32 competing writes, the new ridge memory produced 33/96 and 31/96 exact crossed answers in panel A, and 39/96 and 42/96 in panel B (seeds 201 and 202). The frozen v2.0 interface answered 3/96, 2/96, 3/96 and 1/96 on the identical questions. Each paired improvement had a positive lower 95% confidence bound. Both seeds used the same 24 context groups within a panel. [Results](research/interference-v2-1/RESULTS.md) · [Paired comparisons](research/interference-v2-1/MECHANISMS.md)

The earliest failure was **ordinary full-vocabulary output immediately after storage**. Single-fact hits were 19/48 and 16/48 in A and 19/48 and 18/48 in B. On two-fact assignments, both native answers were correct in only 5–10 of 48 assignments per panel and seed, even though both targets won among the 32 candidates in 42–44 of 48. All four panel-and-seed combinations missed the 80% immediate requirement and the 65% delayed floor. The higher-variation and two-token extension received zero trials. [Gate ledger](research/interference-v2-1/QUALIFICATION_GATES.md) · [Joint answers](research/interference-v2-1/JOINT_SEAL.md)

The selected interface carries 523,280 bytes per stream and uses frozen Qwen’s native vocabulary head. The archive includes numerical predictions and offline replay commands. [Resource measurements](research/interference-v2-1/COSTS.md) · [Public replay](research/interference-v2-1/PUBLIC_REPLAY.md)

**v2.0.0 · PARTIAL at human review.** A bounded associative matrix let frozen Qwen produce unseen single-token answers after a true reset. On two held-out panels, correct-matrix unrestricted scores were 11/32 and 9/32 in A, and 14/32 and 15/32 in B across two seeds. Swapped and zero matrices scored 0/32 throughout. The 80% accuracy gate failed immediately, and 32 subsequent writes reduced crossed recall to 0–3/64. The package includes the label-free inference interface, preregistration, raw predictions, checkpoint hashes, independent recount and reproduction commands. [v2.0 decision](research/associative-v2/RESULTS.md) · [Implementation](research/associative-v2/deploy20.py) · [White paper](WHITEPAPER.md)

**v1.9.0 · HOLD at human review.** Ordinary Qwen answered 24/24 single and 48/48 crossed development questions. Both privileged wiring controls recovered every answer. The L7 answer-position patch recovered 0/24 single and 0/40 observed crossed answers before the registered time cutoff. The four mathematical oracle cases exposed a shortfall in target-directed movement at the native head. A deployable interface remains unresolved. [Decision and costs](research/causal-v1-9/RESULTS.md) · [Raw evidence and replay](research/causal-v1-9/REPLAY.md)

**v1.8.1 correction · HOLD.** Independent replay against the named person gives 5/32 unrestricted and 8/32 candidate-restricted intact crossed answers. All five single-position splice interventions failed the registered rule. [Correction](research/correction-v1-8-1/RESULTS.md) · [White paper](WHITEPAPER.md)

This repository contains a parallel PyTorch toy and a review of a separate experiment that added persistent packet memory to a frozen local Qwen decoder. The toy and the local graft use different computation graphs. The paper describes both and identifies which one produced each result. [White paper](WHITEPAPER.md)

**Research package v1.7.0 · HOLD for human review.** Can the model answer a natural single-fact question after its ordinary context resets? Untouched Qwen with the statement in context answered **8/8** correctly in each held-out panel across the full vocabulary. The selected packet interface answered **0/8** in each panel with the correct bank and **0/8** with its donor, even among 32 candidates. Zeroing the bank, resetting it to its initial state or restoring the recipient's first read on the donor path produced the same exact-recall counts. The immediate development gate failed, blocking the selected interface's crossed and delayed native tests. [v1.7 qualification and decision ledger](evidence/binding_v1_7/RESULTS.md) · [Native controls and intervals](evidence/binding_v1_7/NATIVE_RESULTS.md)

A separate crossed-assignment audit tested whether the historical graft retained which value went with which key. Untouched Qwen with both facts in context recovered 10/16 unrestricted answers in A and 4/16 in B, below the 80% crossed-task competence threshold. The diagnostic succeeded when supplied the true values and consistent orthogonal or random addresses. None of 45 measured stage readers qualified in either panel. The first writer-input reader scored **50% two-choice** in both. These measurements leave open where a usable association first fails. [Historical binding audit](evidence/binding_v1_7/PHASE_A_RESULTS.md) · [Bounded development results](evidence/binding_v1_7/DEV_RESULTS.md) · [Public replay](evidence/binding_v1_7/REVIEW_REPLAY.md)

**Research package v1.6.0 · HOLD for human review.** On the sealed two-fact task, the selected native read interface with gated writes recovered **2/48** cues among 32 candidates with the correct bank and **2/48** after swapping banks. Both had **0/48** unrestricted hits. Untouched Qwen with the ordinary history intact scored **40/48** among the candidates and **1/48** unrestricted. Gated writes kept the twin banks separated through 32 intervening chunks, but the native recall and retention gates failed. The first unresolved step is keyed access to a freshly stored cue through the native model. [Qualification and all decisions](evidence/native_v1_6/RESULTS.md) · [Native retention measurements](evidence/native_v1_6/NATIVE_RETENTION.md)

On the historical single-fact panel, a truncated inverse of the frozen read projection restored all 64 pre-projection decisions of an externally enrolled reader. A separate single-fact development comparison selected the identity-initialized read by native log loss. Its own and swapped banks both had zero exact hits on that development panel. The small language check passed its registered excess-loss tolerance on eight sentences. [Historical projection test](evidence/native_v1_6/PHASE_A_RESULTS.md) · [Development selection](evidence/native_v1_6/READ_RESULTS.md) · [Public replay](evidence/native_v1_6/REVIEW_REPLAY.md)

**Research package v1.5.0.** The first replicated decline came when the read-output projection mapped the attention mixture into the query residual. Enrolled 32-way recall fell from 49/64 to 10/64 familiar and from 59/64 to 16/64 unseen across this boundary. No magnitude-matched intervention qualified as an external or native rescue. Two cue-free chunks also reduced bank recall when packet writes continued. [Read-channel results and figure](evidence/read_v1_5/RESULTS.md) · [Counterfactual geometry](evidence/read_v1_5/GEOMETRY.md) · [Raw data and replay](evidence/read_v1_5/REPLAY.md)

**Research package v1.4.0.** The accumulated packet bank retained readable cue identity at every write. Its enrolled slot-sum reader scored **56/64 familiar and 64/64 unseen** at commit. The first replicated decline was from the final bank to the first query injection. Native Qwen scored **2/64 restricted and 0/64 unrestricted** in each domain under correct, swapped and zero banks. No site met the preregistered Jacobian fidelity criteria in both replications. [Results and figure](evidence/transport_v1_4/RESULTS.md) · [Counterfactual validation](evidence/transport_v1_4/FIDELITY.md) · [Replay](evidence/transport_v1_4/REPLAY.md)

**Research package v1.3.0.** Two independently calibrated readers looked at the same first-writer deposit. The flattened view recovered **3/64 familiar and 9/64 unseen identities** among 32 candidates. Summing the rows and reading their unit direction yielded **46/64 and 61/64**, versus zero hits after swapping in each domain. All candidates had labeled reference examples. First-writer measurement sensitivity passed in both replications. What survives later mixed writes and drives native recall remains unresolved. [First-writer results](evidence/first_writer_v1_3/RESULTS.md) · [All stages](evidence/first_writer_v1_3/STAGES.md) · [Numerical replay](evidence/first_writer_v1_3/REPLAY.md)

**Research package v1.2.0.** On matched keyed streams, both replications showed the first measurable decline in cue discrimination between the first writer input and the sparse deposit. The original-grammar positive control scored **41/64** with the correct bank and **0/64** swapped. On unseen keyed cues the final readout without enrollment scored **1/64** correct and **2/64** swapped. Native packet recall yielded zero unrestricted hits across both keyed domains. On the English panel the web increased mean token NLL against both baselines. All independent suites completed and four dependent claims remained blocked. [Results](evidence/qualification_v1_2/RESULTS.md) · [All gate decisions](evidence/qualification_v1_2/GATES.md) · [Offline replay](evidence/qualification_v1_2/REPLAY.md)

**Research package v1.1.0.** The first unresolved measurement of cue identity was immediately after storage. With matched single-fact histories, the enrolled reader achieved **62.50% and 53.12%** balanced two-choice accuracy on familiar cues in replications A and B and **65.62% and 56.25%** on unseen cues. Neither domain qualified for strong replicated discrimination. Native Qwen with the correct bank scored **50%** in all four cells. With intact ordinary context it chose the correct member of every twin, recovering **53/64** familiar and **24/64** unseen cues over its full vocabulary. The answer-exposed ceiling was **64/64** and **62/64**. [Component diagnosis](evidence/diagnostic_v1_1/RESULTS.md) · [Raw twin measurements](evidence/diagnostic_v1_1/pairs.jsonl) · [Replay](evidence/diagnostic_v1_1/REPLAY.md)

**Research package v1.0.0.** A preregistered test of 64 previously untested cue IDs failed to qualify transferable packet recall. On 100 paired streams, a reader with no labeled examples of those identities scored **4/100** among 32 choices with the correct bank, **2/100** with the donor bank and **4/100** with a zero bank. Native packet recall scored **4/100** under each intervention and **0/100** over the full vocabulary. Ordinary Qwen with the intact history scored **71/100** restricted and **29/100** unrestricted. Demonstrating the answer twice in ordinary context yielded **99/100** and **96/100**. [Unseen-cue results](evidence/unseen_v1/RESULTS.md) · [Raw predictions](evidence/unseen_v1/predictions.jsonl)

On a fresh panel of 100 synthetic streams, the **frozen external packet decoder recovered 69 cues with the correct bank and 1 with the swapped bank**. Qwen's native head, restricted to the same 32 cue IDs, recovered **5 with either bank**. The paired advantage of the external readout over the correct-bank native head was 64 percentage points (95% interval 54–74). The external readout met its secondary criteria. The primary native comparison showed zero observed accuracy gain. [Matched results, controls and replay](evidence/matched/RESULTS.md)

| Archived local Qwen test | Result |
|---|---|
| External linear classifier on frozen banks | 558/768 cues recovered (72.66%, context-clustered 95% interval 67.84–76.82%). Chance was 3.125%. The test reused 32 cue identities and held out distractors. |
| Qwen's full-vocabulary head on the same 100 cues across four conditions | Correct bank 1/100, swapped bank 1/100, untouched Qwen 1/100, six-block mean 0/100. All arms used the same context reset. |
| Effect of bank identity after prior-write gradient training | Swapped minus correct cue NLL was +0.0231 nats per cue, with a paired 95% interval of −0.0044 to +0.0585. A cue-specific benefit remains unresolved. |

Under bounded deposits, the packet recurrence bounds the state norm. Holding later deposits fixed at decay 0.9, ten more updates leave **34.87% of an isolated write's amplitude** and **12.16% of its squared norm**. The proof and a two-write example that erases the signal are in the paper. [Derivation and limitations](WHITEPAPER.md#2-what-the-recurrence-proves)

## Verify the published numbers

Run these commands from the repository root. The first two use the Python standard library. The third also needs NumPy. They operate on arithmetic and archived scores, without loading a model.

```sh
python simulate_decay.py
python evidence/verify.py
python evidence/verify.py --intervals
```

The evidence includes synthetic trial rows for both native fits, held-out classifier predictions, configuration and artifact digests. The local Qwen checkpoint, graft and fitted classifier are outside this review package. The public toy uses unmasked attention, a batch-shared bank and a detached state commit. Its training loop serves as a design illustration. [Evidence and replay scope](evidence/README.md) · [Toy](interior_web.py) · [Toy trainer](train.py)

The seven follow-up evaluations through v1.5 each used one frozen inference run. Their archived scores and routing can be recounted with `python -B evidence/read_v1_5/verify_archive.py` and `python -B evidence/read_v1_5/geometry_checks.py`. Version 1.6 used separate bounded development and qualification workers. Replay the v1.6 scores with `python -B evidence/native_v1_6/analyze.py --out replay-summary.json` using a fresh output path. The v1.7 score replay, historical binding audit and independent recount have separate commands in the current review package. Further experiments and merge await human review. [v1.7 replay and hashes](evidence/binding_v1_7/REVIEW_REPLAY.md) · [v1.6 replay and hashes](evidence/native_v1_6/REVIEW_REPLAY.md) · [Study review](STUDY_REVIEW.md) · [License](LICENSE)
