# v2.4 · Write-time native alignment

This registration starts from [the v2.3 review](../reliable-v2-3/RESULTS.md) at `faf93c592c5142dea6525fe1e4bdb519ada8cbcb`. Preserve that review, all prior evidence and main. One supervised development stage, a published checkpoint freeze and one sealed evaluation. No revision of these criteria, substitution, further fitting or merge after inspecting the holdouts.

## Hypothesis and controls

An observed word that wins against the whole frozen vocabulary at STORE may remain a winner after ridge retrieval and combination with the query. Compare A (the actual inherited v2.2 D system), B (unit effective output row) and C (robust unit direction). Use direct and two-scalar gated blends for B and C. Include A with direct expression and B/C through inherited expression as offline matched controls. The [geometry specification](MATH.md) and [development rules](DEVELOPMENT.md) are part of this registration, including solver limits, tie handling, training losses, exact schedule, arm ranking and simplicity bands. No query-time coefficient search.

Freeze local Qwen3.6-35B-A3B Q4, its output normalization and head, the surgery adapter, key, query and confidence maps, and all inherited weights. Require the original [ridge](../interference-v2-1/results/freeze.json) and [D](../expression-v2-2/results/freeze.json) hashes. Each stream carries only 523,280 fp32-state bytes. The [deployed interface](store24.py) observes the last token of each incoming STORE chunk. It has no semantic parser. READ uses only numerical state and the reset query. No candidate IDs, history, saved labels or fitted decoder enter READ. Require the inherited reset test and exact zero-state equivalence. Share repeated current-chunk computation across matched trials only in the measurement harness. Check repeated frozen features and record every distinct aligned STORE input per split. Time separate uncached requests on group 0 in each panel, assignment 0, seed 201, one and two immediate facts, all five arms and both history references. These are descriptive timings.

## Data, resources and freezing

Use the [published token books](panels/sha256.json) from [panels24.py](panels24.py), seeds 241071, 242071, 243071 and 244071 for training, development, A and B. They have 64, 32, 24 and 24 independent twin groups respectively. Split candidate pools are disjoint and exclude the candidate pools from v1.9 through v2.3. Newness refers to experimental labels, not pretraining. The prompts use synthetic labels, including mechanically formed words. Separate 32 ordinary-text completions per split. Use training only to optimize the four two-scalar gates. Monitor on 16 development groups and select on the other 16. Publish the selected common arm and all ten checkpoint hashes before the holdout. A completed development selection advances once even if its own validation gates failed. An incomplete development stage blocks the seal.

One local CPU worker, inherited workstation lock, eight logical CPUs, 48 GiB process-tree working-set ceiling, 1 GiB output ceiling, 10,800 seconds development and 14,400 seconds sealed including conditional extensions, 25,200 seconds aggregate guarded wall time. Count head setup, working memory, solving and checking as well as live STORE and READ. Report offline replay and documentation outside the worker budget. No hidden precomputation of held-out answer directions. No replacement run on failure. [Supervisor](guard24.py) · [Native entry](run24.py)

## Primary decision

For each panel and both seeds (201, 202), score reciprocal assignments on the same query under correct, physically swapped and zero banks. Confirm zero matches disabled. Score one fact and both keys of two crossed facts immediately, then after 2, 8 and 32 unrelated or competing updates. Each cell has 24 independent twin groups. Use the full 248,320-token output for decisions. Report candidate top-1 among 32, full-head margins and NLL separately. Compare ordinary intact Qwen and an actual 523,280-byte packed replay ring on the first 12 immediate and first four delayed groups per cell. Both references retain the whole short history. Do not count them as independent evidence or as reset systems.

| Gate for selected arm | Required separately in every applicable cell, panel and seed |
|---|---|
| Immediate | Unrestricted individual accuracy at least 80% for each fact count. |
| Delay | Unrestricted individual accuracy at least 65%. Paired lower 95% bound of delayed accuracy minus 0.8 times immediate at least zero (numerical slack 1e-12). |
| Binding | At least 80% of crossed assignments get both keys right, with positive lower 95% bound on the signed crossed interaction D, at every delay including zero. |
| Dependence | Positive lower 95% bounds on unrestricted correct minus swapped and correct minus zero. |
| Preservation | Fresh and carried ordinary-text excess target NLL each have upper paired 95% bound at most 0.25 nats versus disabled Qwen. |
| Integrity | Complete grid, frozen hashes, verified reset, zero-state parity and state budget. |

Follow [inherited scoring](../interference-v2-1/qualification21.py). D is the difference of the two assignment contrasts in value-0 minus value-1 logits across keys, divided by four. Bootstrap whole paired twin groups or language prompts, 10,000 PCG64 draws with seed 210901. Intervals are pointwise conditional on the fitted seed and panel. Repeated seeds, queries and delays do not create independent contexts. Report all arms, including paired full accuracy, margin, NLL and binding contrasts. No pooled gate or multiplicity-adjusted discovery claim.

## Diagnosis and continuation

After predictions, audit direction, raw retrieval and final winner on identical rows. A failed numerical check is unresolved. A verified direction followed by a raw miss localizes a lost win before blending. A raw win lost under direct blending implicates query competition. Compare gated against direct on the identical retrieved vector, and against removing only background attenuation at fixed gain. Count rescues and harms in both directions. A loose norm bound alone diagnoses nothing. [Diagnostics](diagnose24.py) · [Sealed scorer](qualification24.py)

All primary gates give FULL at the initial stage. Any measured primary failure gives HOLD. Missing required evidence gives INCOMPLETE. Only FULL triggers the [two extensions](secondary24.py) immediately. On the first eight groups per panel, both assignments, test varied grammar/positions and two greedy tokens with no teacher forcing. For each task, panel and seed require at least 80% exact sequences and positive paired lower 95% bounds against both swapped and zero. Initial success with failed extension gives PARTIAL. Only both successes permit prospective capacity, revision, paraphrase and composition testing under a separate frozen protocol. No claim of semantic memory. Stop for human review before merging.

## Relation to prior work

[Grivas, Bogoychev and Lopez (2022)](https://aclanthology.org/2022.acl-long.465/) study whether a vocabulary class can ever win under a fixed output matrix. Here the question is whether an observed, bounded direction tolerates real retrieval and query perturbations. [Morrill and Zemel, DeltaNet-PC](https://arxiv.org/html/2610.15185v1) relate associative updates to recursive least squares. The ridge state is inherited. This study tests value construction and expression and makes no algorithmic priority or head-to-head performance claim.
