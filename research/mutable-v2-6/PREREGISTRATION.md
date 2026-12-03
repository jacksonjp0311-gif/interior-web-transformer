# IWT v2.6.0 · Mutable numerical knowledge

This review commit freezes the entire candidate, controls, scorer, token books and budget before native scoring. Parent is main `38247729ae37322312b99140ac77177cbe1a5490`. There is one qualification, no fitting, sweep, model selection or adaptation. Stop after this campaign at human review. Missing evidence, mismatched hashes, a failed reset, an exhausted resource or a broken integrity check means INCOMPLETE. Preserve partial receipts and do not retry scored cases.

## What changes

Compare the [packed active bank](bank26.py) with unchanged v2.5 shared ridge on the same current chunks. Both use frozen role selectors, lexical ordinal addresses, observed scaled output rows, signed end, B_gate and the full native Q4 vocabulary. Verify the two historical seeds 201 and 202 against the checkpoint maps for [v2.1](../interference-v2-1/results/freeze.json), [v2.2](../expression-v2-2/results/freeze.json), [v2.4](../alignment-v2-4/results/freeze.json) and [v2.5](../ordered-v2-5/results/freeze.json). Use the same [local model, loader and graft](../ordered-v2-5/results/seal/runtime_resource.json). The old bank accumulates all observed writes. DELETE has no old equivalent and is a no-op there.

Select whole-binding replacement with reject-on-full in advance. No eviction in the candidate. Require a matching 64-bit embedding digest, ordinal and exact admitted address plus positive historical coverage confidence. Reject conflicting witnesses or absolute address cosine at least 0.999999 between distinct slots. See [math](MATH.md). Charge all 515,636 allocated bytes, including unused slots and padding, and a one-byte temporary cursor. Cap is 61 numerical ordinals and four tokens per binding. No token table, historical prompt or old activation is available to the deployed [stream](mutable26.py). DELETE is an explicit API operation with an ordinary current key/relation question. No natural-language command recognition claim.

Before model execution pass the numerical, fixture, design and replay tests. Use the inherited reset check on two historical training chunks with maximum logit error 0.001 and trace validation. Batch identical reset queries and actual generated prefixes in an evaluation-only scratch cache. No STORE populates that cache. Always recompute a separate uncached query triplet per stratum and check state purity and cursor isolation.

## Design

[Token books and identity exclusions](DATA.md) · [Frozen digests](panels/sha256.json) · [Histories](tasks26.py)

Use the two disjoint panels A and B with 12 independent base contexts each, and evaluate both frozen seeds on each. Matched relocations use a rotating subset of the known grammar. This is a new revision design, not a rerun of the full historical position factorial. Each context has two reciprocal assignments. The second changes the unrelated value as well, so every positive endpoint has a contrasting physical donor with the identical question. Use the other assignment's actual native answer as swapped. Also run an order-only test holding the unrelated fact and all STORE chunks fixed as a multiset, reversing just the final two. Report the q0 advantage and paired interval separately.

| Primary task | Writes after the unrelated fact | Primary measurements |
|---|---|---|
| reverse | A then B or B then A | latest and unchanged |
| restore | A B A or B A B | latest and unchanged |
| repeat | A A A B or B B B A | minority latest and unchanged |
| grow, shrink | same two unequal lengths in opposite orders | replacement and stale suffix |
| relations | first, second relation on same key, replacement | latest, unrelated key and other relation |
| delay32 | reverse followed by 32 distinct competitor chunks | same two queries as reverse |
| delete, absent | reverse then DELETE, or reverse with a never-written question | routing on missing key and surviving fact |

Always retain selector failures. Count committed slots and facts separately from presented chunks. A dictionary control uses the same **predicted** roles and exact ID lists with last-write-wins. It is isolated from native inference. Independently run the empty bank and disabled model, requiring identical tokens and no empty activations. On reverse groups 0–3 and delayed group 0 run both assignments and both questions through intact Qwen and an equal-allocation 515,636-byte uint32 token ring including an eight-byte header. Share deterministic native computation only after confirming equal prefixes. These controls have no signed stop and always emit four tokens. Report prefix as well as exact.

## Frozen decisions

Unrestricted greedy generation uses just the current query, actual emitted prefix and bank. Stop after a positive signed end on an active step or after four tokens. Score exact emitted list equality including length, with cap-only termination and signed-end success separately. No masking, gold prefixes or answer lengths at READ. Log raw read winners on the generated path, native winners and runners, confidence, membership, activation, stop and head lead. A null target measures absence of injection across all steps, not semantic abstention.

Use [the frozen scorer](audit26.py). Require every gate separately in A/201, A/202, B/201 and B/202. For each task average paired observations within base context, resampling whole contexts with 10,000 NumPy PCG64 draws at seed 210901 for pointwise 95% percentile intervals. Use the same draws for paired differences. For language resample the 32 prompts, conditional on the fixed assigned background. Shared panels across seeds and shared competitor pools do not add independent replications. No population certainty from point intervals or familywise significance claim.

* Require at least 95% exact unique STORE and query roles separately, including competitors.
* On every primary task require at least 90% latest exact when present and 90% unchanged exact, pooling the two unchanged questions within relations. Also require 80% immediate or 65% delayed overall and at each represented target length, and 80% joint exact across all present keys per bank. On delay32 require the lower bound of paired exact minus 0.8 times immediate reverse exact at least zero within 1e-12.
* Require strictly positive lower bounds over both swapped and empty on each task's positive queries and separately on its latest subset. Require strictly positive lower bound on latest reverse minus frozen v2.5. The reverse pair tests recency, whereas restore also rewards the majority. Report frozen contrasts for every other task without requiring a gain where the control can already succeed.
* Require at least 80% complete nonactivation on each of deletion and absent. Ordinary language requires exact fresh equality and paired upper 95% excess target NLL at most 0.25 nats for fresh and carried versus disabled. Record all false activations.
* Only a complete primary pass after independent replay opens extraA and extraB. Each has eight fresh groups and two assignments. Test prefixed grammar with a conflicting revision, then scripted two-hop composition with the actual first emitted token inserted as the next key even when wrong. Require 80% exact for each task in each extra panel and seed, counting both hops jointly for composition. A fixed question renderer supplies the second relation. This does not establish spontaneous reasoning.

Two separate limits also govern the overall claim. Neither opens nor closes conditional testing.

1. Query **every** address in the nested 1, 8, 16, 32, 48 and 61 single-token loads and their value-permuted donors. Require 90% exact at each load per stratum for the capacity gate. One nested history per panel gives descriptive fractions without independent-row intervals. Separately fill to 61 actual slots with the registered reserve order of [one-token requests](saturation26.py) if necessary. Keep initial misses in the matched sweep. Challenge a full bank with the next new binding. Verify rejection without mutation, separately insert with oldest-whole-binding FIFO, and query all attempted facts on both snapshots. No policy selection.
2. For an active-injection stress test couple a known current query address to an ordinary prompt's native residual, bypassing the prompt's selector rejection only in this diagnostic. Require all 32 residuals changed and the upper paired 95% excess NLL at most 0.25 nats per stratum for a preservation claim under injection. Report actual activation and excess separately from ordinary use.

Overall PASS requires primary, capacity, forced preservation and both conditional tasks. Otherwise HOLD, preserving any narrower passes. Identify the earliest measured failure using roles, transaction, gate membership, raw read, end and native expression. No causal attribution solely from an argmax miss.

## Resources and integrity

Use [one offline Windows job](guard26.py) with the shared workstation lock, at most eight logical CPUs, 21,600 seconds including 45 seconds reserve, sampled 48 GiB working-set limit and 1 GiB output ceiling. CPU only. Record supervisor totals, native path times, uncached requests, geometry, and 20 timed dual solves after one warmup per load and assignment. Include validation overhead in end-to-end measurements. Preserve all raw receipts and historical hashes. No weights or private paths in the release. No automatic merge or further cycle.
