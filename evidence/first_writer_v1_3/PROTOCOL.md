# First-writer diagnostic v1.3.0

## Prior result and question

Start from v1.2.0 commit `81d5d9c73f7fb704187dfc841fa0153382fae35a`. Its familiar copy-grammar external reader recovered 41/64 cues versus 0/64 with the donor bank. Under a different, matched keyed grammar, first-writer input discrimination fell at the sparse deposit. Transferable packet recall, native transfer, capacity across the grid and practical utility remained blocked. The present observational test asks where the first decline occurs under a fixed reader and whether a different view of the *same deposit* recovers the cue. The original positive control and all writer measurements run even if a decision fails. [v1.2 writer results](../qualification_v1_2/WRITER_RESULTS.md) · [Previous decision ledger](../qualification_v1_2/GATES.md)

## Experimental units and independence

Two prespecified replications A and B use seeds 20270311 and 20270312. Each has 16 independently drawn neutral contexts, with a familiar twin and an unseen twin in the same context. Twins differ in their single cue, use the same key (100) and neutral tokens, and have the four-token history `[neutral, key, cue, neutral]`. Each of 32 identities occurs once per domain per replication. Familiar IDs are 0–31. The unseen alphabets are 16384–16415 for A and 16416–16447 for B. Fresh neutrals exclude historical and reference contexts. For each domain and replication, two labeled reference contexts cross every candidate for prototypes, and a third sets score scale. These 384 reference streams are separate from the 128 keyed evaluation streams. A further 64 original-grammar streams hold `[cue, distractor, distractor, distractor]`, with twin-matched odd distractor triples excluded from all earlier copy panels. All measurements are made at the last storage prefix before a query. There are no native-output or delayed-retention measurements in this cycle. [Input generator and manifest](INPUTS.md) · [Sealed rows](panels.json)

## Representations and paired controls

Observe one ordinary frozen forward per batch. The first writer has two parallel maps of the same input. A top-four selection and softmax determine positive weights. Each selected row receives a scaled copy of the value vector. The sparse matrix then enters the capped write recurrence. Each observation has its own enrolled reader per replication and domain.

| Observation | Recorded representation | Interpretation |
|---|---|---|
| `input` | 2,048-dimensional causal prefix mean | Common input to both maps |
| `value` | Dense value projection | Content branch |
| `address` | 64 raw address logits | Address branch before selection |
| `mask`, `weights` | Binary membership and temperature-5 top-four softmax weights in the original 64-slot order | Which slots were selected and their relative mass |
| `routed` | Flattened uncapped slot-by-value matrix | First joint representation of content and address |
| `deposit` | Same matrix after each row is capped at unit norm | First sparse deposit used by the frozen graft |
| `bank1` | Actual first-splice bank | Checks the known decay and contribution of the carry-in |
| `commit` | Actual final fifth-splice bank compared with the state carried out of the chunk | Includes four more writes and intervening residual updates |
| `unit_value`, `pooled_direction` | Unit dense value and unit slot-sum of the capped deposit | Predeclared test of sensitivity to slot layout |

For nonzero dense value $v$ and weights $w_j$, the capped row is $d_j=w_jv/\max(1,w_j\lVert v\rVert)$. Its coefficient is nonnegative, and at least one row has positive coefficient. Summing the rows and normalizing therefore recovers the unit direction of $v$ in exact arithmetic. This establishes a recoverable direction for one isolated deposit. It supplies no inverse for the original input, and no corresponding identity for the final bank after multiple writes. Record support, weights, cap behavior, directional agreement and the reconstructed recurrence against actual observations. A numerical failure is reported as an instrumentation issue.

Use the same fixed reader construction as v1.2. For each stage separately, center each prototype context, average same-class features, normalize class directions, score centered observations by cosine, and divide scores by the within-row-centered score RMS on the third context (floor $10^{-8}$). Literal zeros and donor swaps use the same frozen reader. Resolve 32-way ties by the first candidate in ascending ID order. Original-grammar controls use the historical frozen affine ridge on the actual committed bank. Reference-derived quantities are sealed before evaluation. Reader enrollment supplies labels for every candidate including the novel identities. This study cannot qualify recall without enrollment.

## Outcomes and decision rules

For a twin with identities $a,b$, write $m_i=s(a\mid i)-s(b\mid i)$. The symmetric margin is $M=(m_a-m_b)/2$. Balanced two-choice accuracy is the mean of the two truth-versus-foil decisions, with ties scored one half. Record exact 32-way accuracy, twin distance, own–swapped and own–zero differences and score distributions for each representation. Margin units are stage-specific reference dispersions. Donor exchange reverses the sign of the margin. Independent clusters are whole four-lane keyed contexts and whole original-grammar pairs. Use 20,000 percentile bootstrap draws, seed 130311, with shared indices for paired differences. Report A and B, plus descriptive pooled estimates stratified by replication. Confidence intervals are pointwise, conditional on the fixed alphabets, enrolled references, model and adapter.

| Decision | Fixed requirement in **each** replication |
|---|---|
| Original-grammar positive control | Own 32-way accuracy ≥40%, with lower 95% endpoint above 1/32. Own gains over swapped and zero each ≥20 percentage points, each lower endpoint positive. |
| Strong discrimination at a representation | Own balanced two-choice ≥65%, lower endpoint >50%, and own symmetric-margin lower endpoint >0. |
| Measurable decline along a tested edge | Earlier stage strong, paired earlier-minus-later balanced two-choice ≥10 points, and lower endpoint >0. Test input→value, input→address, address→mask, address→weights, value→routed, weights→routed, routed→deposit, deposit→bank1, bank1→commit. Mask→weights is an additional descriptive contrast between two views of selected slots. Input→deposit tests replication of the earlier overall decline. |
| Rescue by the alternative deposit view | Pooled-direction reader strong, and paired pooled-direction minus flattened-deposit balanced accuracy ≥10 points with lower endpoint >0. |
| Recovery of the dense value direction in the assay | Unit-value and pooled-direction readers both strong, identical two-choice accuracies in every twin, and absolute difference of mean symmetric margins ≤0.001 in each replication. Report separately from the numerical vector identity. |

Report all primitive results, even if the original-grammar or input→deposit criteria fail. Broad claims about localization of the historical effect or measurement sensitivity depend on the positive control and replicated anchor in the corresponding domain. Interpret parallel address and value branches independently. Call the earliest evidenced drops on each path, report the first stages that miss the strong criterion, and identify the first joint routing/capping comparison. A weak address-only reader can reflect legitimate cue-invariant addressing. A later rescue supports sensitivity of the flattened-deposit measurement. An absent rescue leaves signal availability unresolved. These are measurements of access by specified readers. Swaps intervene on which measurement is supplied to an external reader. The experiment does not intervene on the model's causal use of any internal step.

## Resource and publication checkpoint

One guarded offline CPU run. Maximum 1,800 seconds elapsed, eight eligible logical CPUs, 48 GiB working set per worker process and 1 GiB new run output. Use the inherited v1.2 Windows guard. Verify the GGUF, ggml, surgery source, adapter, prior ridge and panel hashes before scoring. Freeze model and adapter, use evaluation mode and disable gradients. No parameter updates, model downloads, protocol changes after sealing, adaptive reader selection or second evaluation. Archive available observations if a resource limit interrupts the worker, and label unevaluated claims incomplete. Publish sanitized score rows, diagnostics, timing/resource receipts, calibration hashes and an analysis replay on the review branch. Stop for human review. [Replay and resource commands](REPLAY.md)
