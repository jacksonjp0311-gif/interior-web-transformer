# Interior Web Transformer v1.8.0 · Native binding observability

**HOLD at human review. No splice terminal passed the causal rule, so the bridge was not trained and the sealed panels were not scored.**

The scored development run used commit `243fd10f093f166c403f2dbe19a59583f4b2cd72` on `research/observability-v1-8`. The frozen preregistration is `038009ba4a04874b7759f21bd5947ef7cf9523d5`. An earlier process stopped before any prediction because `hidden[:, -1:0]` is an empty slice. That directory was discarded. The repair resolves a negative logit index to the last position. Thresholds, seeds, panel hashes, and decision rules stayed as preregistered.

Intact Qwen answered every development single-fact prompt. Replacing the final normalized residual reproduced the donor logits in every group. Replacing the post-MLP state at layer 40 did the same and is an oracle. None of the five splice terminals made the frozen head adopt the donor answer often enough. The carried packet scored no restricted or unrestricted hit. These measurements do not establish native packet memory.

## Competence and wiring

The development panel has eight context groups and two value assignments. Intact unrestricted accuracy was 16 of 16 prompts, and restricted accuracy was 16 of 16. The recorded group mean is 1, with a 95% interval of [1, 1]. The worker continues past this capture only when the binary head margin matches the direct logit gap. It then swapped the entire final normalized residual into the position-matched reset. That wiring check passed in 8 of 8 groups. Wiring is a transport sanity check. It is not a memory result.

## Causal sites

Each qualifying trial restores one answer-position vector from the intact history into the position-matched reset. Restoration uses the saved margin. A site needs at least half of its scored groups at R ≥ 0.50 and at least half matching the donor's unrestricted answer, with the random, zero, same-history, and wrong-history controls inside their caps. Eight groups were scored at every site. Every denominator was large enough. Same-history patches left the answer unchanged. Zero-state and wrong-history controls matched the forbidden answer in 0 of 8 groups. No matched-norm random patch matched the donor. Every site's mean random restoration stayed below 0.25.

| Site | Role | R ≥ 0.50 | Donor answer | Judgment |
|---|---|---:|---:|---|
| L7.post_mlp | qualifying | 0 of 8 | 0 of 8 | FAIL |
| L14.post_mlp | qualifying | 0 of 8 | 0 of 8 | FAIL |
| L21.post_mlp | qualifying | 0 of 8 | 0 of 8 | FAIL |
| L28.post_mlp | qualifying | 0 of 8 | 0 of 8 | FAIL |
| L34.post_mlp | qualifying | 4 of 8 | 1 of 8 | FAIL |
| L40.post_mlp | oracle | 8 of 8 | 8 of 8 | ORACLE_ONLY |

L34 is the narrowest qualifying miss. Its restoration count meets the half-group bar, and its donor-identity count is 1 of 8. The other four splice terminals miss both bars. L40 restores the donor answer in every group. The protocol records that layer as an oracle because it is not a splice terminal, and the replay marks `memory_site` false. `decision.json` lists the five failing splice sites. The oracle rows are in `development/causal.jsonl`.

The matched-difference intervention is the same tensor as full replacement at one aligned position, so it was not run as a second forward. The non-qualifying multi-position diagnostic at L34 was not executed.

## Probes on intact history

The frozen probes were fit on the development captures before the packet comparison. Of 123 sites, 65 were `MEASURABLE`, 16 were `UNMEASURABLE`, and 42 were `INVALID_PROBE`. An invalid or unmeasurable probe means the linear instrument failed its own control. It does not mean the fact is absent.

L14.post_mlp and L21.post_mlp were measurable, with group, template, and identity-holdout accuracy 0.875. L7.post_mlp, L34.post_mlp, L40.post_mlp, and the final norm failed the shuffle ceiling of 0.60. The final norm still had group accuracy 1.0, and the wiring swap at that tensor restored the donor logits. The readable-probe result and the causal-swap result come apart: two early splice terminals clear the probe, and the output oracle clears the swap.

## Carried packet

After a genuine write and a context reset, the native head scored 0 of 8 unrestricted and 0 of 8 restricted with the written bank, 0 of 8 and 0 of 8 with the swapped bank, and 0 of 8 and 0 of 8 with a zero bank. Recorded mean true-minus-foil margins were −0.283, +0.275, and −0.148. The positive swapped margin points at the same value preference as the negative own-bank margin. It is not a bank-specific hit.

Address vectors are 64-dimensional and were marked `WIDTH_MISMATCH` at all five splices. Packet states were compared with a frozen intact probe only where that probe was measurable and the widths matched. At L14 and L21, sign agreement was 8 of 16 or 9 of 16 for the value, deposit, commit, mixture, projection, and residual summaries, and 11 of 16 for the writer input. L7, L28, and L34 stayed unmeasured on the packet because their intact probes did not clear. This comparison is a diagnostic. It is not a native-memory pass.

## Crossed intact control

Crossed intact competence is the group mean of four prompts. The recorded mean is 0.4375, from 14 of 32 prompts, with interval 0.21875 to 0.6875. That is below the 80% bar, so crossed claims stay blocked and the single-fact localization stands. The recorded interaction mean in `development/crossed.json` is −0.8206869959831238, with interval −1.248149961233139 to −0.4364468641579151. No packet crossed gate was opened.

## Gates that did not run

The development decision is `HOLD` / `no_qualifying_causal_site`. The bridge, both sealed panels, delay lengths 0, 2, 8, and 32, the competing fact, retention, and ordinary-language noninferiority did not run. The preregistered bridge budget is one training seed. That seed was not used. Oracle performance is not counted as a native pass.

## Cost and replay

The worker recorded 344 forwards, 4,352 prompt-token positions, and 2,901.594 wall seconds on eight CPU threads. Peak memory was not recorded. The checkpoint was the pinned local Q4 GGUF. Nothing was downloaded. Panel SHA-256 values match `panels/panel_sha256.json`, including the sealed files, which were hashed and not parsed for scores.

`development/replay_gates.json` recomputes the site judgments from `causal.jsonl` with `verify_obs.py`. That replay does not load Qwen and does not refit a probe. File sizes and SHA-256 values are in `development/sha256.json`.

Raw rows: [predictions](development/predictions.jsonl), [causal records](development/causal.jsonl), [probes](development/probes.json), [packet observations](development/packet.jsonl), [crossed intact summary](development/crossed.json), [decision](development/decision.json).
