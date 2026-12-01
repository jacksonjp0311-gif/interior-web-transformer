# v1.8.0 preregistration · Native binding observability and causal transport

James Jackson. Parent commit `3295ec70d7192951c406c114f1ea4cfce5979a17`. This file, the executable thresholds in `preregistered.py`, and the panel hashes are frozen before any scored Qwen forward. A sealed score must not change a threshold, a site list, a seed, or a training budget.

## Question

Can the carried packet bank move the frozen Qwen vocabulary head after a real context reset, at a place where an intact activation is already known to be causally sufficient? v1.7 showed intact single-fact recall of 8/8 against packet recall of 0/8, with 0/45 stage probes passing and both privileged associative controls at 16/16. Those probes do not show that the binding was absent. This version first qualifies the measurement on intact Qwen, then asks whether a patch at that site restores the native margin, and only then whether the bank can drive it.

## What counts

The qualifying decision is the frozen model's own next-token argmax and logit margin. The forward receives the current token chunk and, on packet trials, one float32 64×2048 bank. It does not receive labels, a candidate list, a retrieved answer, the donor history, or an external decoder. Final-norm restoration and last-layer restoration are wiring controls. Privileged associative oracles and linear probes do not pass a native gate. A probe that fails its intact control is `UNMEASURABLE`. That status is not a claim that the information is missing.

## Panels

Eight independent context groups in each of train, development, A, and B. Train, development, and A use disjoint familiar words. B uses a disjoint unseen list. Names, values, templates, and groups do not cross splits. Each group has two keys and two values. Histories A and C exchange those values and keep the same token multiset. The single-fact pair uses the same key with each value. Queries are the statement prefix, so the scored token is the next token. At delays 2, 8, and 32, the unrelated chunk and the competing fact are padded with the same pad token until their token lengths match. A position-matched control repeats a pad token so the query occupies the same absolute positions as in the intact prompt. A genuine reset is the query alone, with positions restarted at 0. Tokenization uses the pinned GGUF vocabulary, BOS off, and no model forward.

## Margin

For a final normalized residual h and native head rows u, with bias 0 because this head has no bias term,

m(h) = (u1 − u2)·h.

D = [m(A,q1) − m(C,q1) − m(A,q2) + m(C,q2)] / 4, using one fixed value order. The mean of the four true-minus-foil margins equals D when each foil is the other value. Additive query-only and bank-only shifts cancel. R = (m_patch − m_reset) / (m_intact − m_reset). The denominator must exceed 0.5. Otherwise that group is blocked, not scored as zero. Negative R and R above 1 are kept. At one aligned position, adding the donor-minus-recipient difference is the same tensor as replacing the position with the donor. The worker records that identity and does not spend a second forward on it. The executed arms are full replacement, a same-norm random vector, same-history, zero, and wrong-history.

The worker checks that m(h) matches the direct logit gap to 1e-4, and that swapping the donor's final normalized residual into the recipient reproduces the donor logits to 1e-3. If either check fails, the campaign stops. The failure is the measurement apparatus, not memory.

## Sites

The published decoder is 40 layers in blocks of 7, 7, 7, 7, 6, and 6. Partial sums are 7, 14, 21, 28, 34, and 40. The loaded `Surgery.blocks` partition is recomputed at startup. A mismatch aborts before scoring. Qualifying injection sites are the post-MLP residuals at the first five ends, which are the splice terminals: L7, L14, L21, L28, and L34. `final_norm` and L40.post_mlp are oracle controls. They cannot license a bridge. The trace also stores input embeddings, pre-attention residuals, post-attention residuals, and post-MLP residuals at the key, value, and answer positions. Interventions are exact replacements or additions inside the native forward. No Jacobian is used. A multi-position patch that includes the value token is reported and cannot qualify. A position-mismatched genuine reset cannot qualify a site.

## Probes

One scale per site is fit by least squares on development groups, with leave-one-group-out, leave-one-template-out, and leave-one-identity-out. Each group contributes two intact histories, one for each value. The fixed contrast target is +1 for the group's first value and −1 for the second. The readout direction is the frozen head difference u1 − u2, so a held-out word is still scored. Identity-only is that label feature and must score 100%. Bag-of-values, shuffled-label, and random-feature controls are required. A site is measurable only when group holdout is at least 75%, template and identity holdouts are at least 65%, every leave-one-group scale is positive, and group accuracy beats the random-feature mean by 15 points. The apparatus is invalid if the identity control is below 100% or a null control's mean exceeds 60%. The scale applied to packet traces is fit once on all development rows and is not refit.

## Causal rule

On position-matched single-fact trials, a qualifying site passes development only when at least 6 groups have a large enough denominator and all of the following hold: at least 50% have R ≥ 0.5, at least 50% match the donor's unrestricted argmax, the same-norm random control has mean R below 0.25 and a lower donor-match rate, same-history patching changes no answer, and zero-state and wrong-history donor matches of the recipient's true answer are at most 25%. Same-history change marks the patch invalid and stops interpretation.

## Bridge

Intact single-fact competence is the mean, across the eight development groups, of unrestricted accuracy on the two value assignments. The stop threshold remains 80%. Crossed intact competence is the mean across groups of the four intact prompts (both assignments, both queries). Below 80%, crossed claims stay blocked and the single-fact localization still stands.

A bridge is trained only for a site that passes the causal rule. Qwen stays frozen. The bridge adds its vector to the splice output at the answer position, which is the residual later layers consume. It does not see labels, a candidate list, or a teacher activation. The bank summary is the mean of the 64 carried slots. The query vector is the detached residual at that position before the addition. Writer-only adds that same vector to every slot of the committed bank and then uses the ordinary reader, so the update survives the reset. Joint uses one shared module for both operations. The original graft has no bridge parameters. Each trained arm runs 4 Adam steps at learning rate 0.05, rank 4, and seed 180301, once for each λ in {0.25, 0.5}. The lower final development loss selects λ. The arm with the lowest final development loss is the only gate candidate. The other arms are reported and do not receive a separate pass. μ = 0.25, δ = 1, and the language weight ν = 0.5. The loss is cross-entropy plus λ KL(intact || packet) plus a hinge on the correct-versus-swapped margin plus the language excess. Teacher residuals and intact log probabilities are training targets, never evaluation inputs. Development language examples are `qualification_v1_2` `language[0:4]`. Sealed language examples are `language[8:16]`. The development single-fact gate is 50% restricted, 25% unrestricted, intact competence at least 80%, and positive lower ends for the margin and for the swapped and zero contrasts. Crossed binding and delay stay closed until that gate passes. If it does not, the study stops.

## Sealed panels and stop rule

Sealed A and B are scored only for a bridge that passed development, and only with frozen weights. Two seeds are not available: the preregistered budget is one training seed. That limit is reported, not widened after a score. Retention at delays 2, 8, and 32, including a competing fact, requires delayed accuracy − 0.8 × immediate accuracy ≥ −1e-12 when immediate recall is positive. Ordinary-language excess must be at most 0.25 nats. Intervals are 10,000 group-level bootstrap draws, seed 180001.

The development worker has 3,600 seconds and the sealed worker 1,800, eight logical CPUs, and the local Q4 checkpoint. No download. Sealed single-fact arms run before crossed binding, then delays in the order 2, 8, and 32, each followed by the competing-fact variant at that length. An endpoint that the clock does not reach is `BLOCKED`. The campaign reports the earliest unresolved failure and does not add a mechanism that was not in this file.

## Replay

Unit tests, which do not load the checkpoint:

```
python -B -m unittest test_observability.py
```

Run that command from `research/observability-v1-8`. Panel generation and the model worker are recorded with their own commands in `REPLAY.md` after the inputs exist. Panel generation is not a scored forward.
