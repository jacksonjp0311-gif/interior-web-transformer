# Transport decisions, v1.4.0

A primitive passes when both independent input replications satisfy its preregistered requirements. A dependent decision lists unmet prerequisites. Each bootstrap interval is pointwise and paired within whole contexts or original-grammar twin pairs. [Frozen protocol](PROTOCOL.md) · [Every estimate, interval and five-number distribution](summary.json)

## Original grammar

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `original_grammar` | Pass | Pass | **PASS** | — |
| `first_control/familiar` | Pass | Pass | **PASS** | — |
| `first_control/unseen` | Pass | Pass | **PASS** | — |

## Discrimination by stage

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `strong/familiar/first` | Pass | Pass | **PASS** | — |
| `strong/familiar/bank1` | Pass | Pass | **PASS** | — |
| `strong/familiar/bank2` | Pass | Pass | **PASS** | — |
| `strong/familiar/bank3` | Pass | Pass | **PASS** | — |
| `strong/familiar/bank4` | Pass | Pass | **PASS** | — |
| `strong/familiar/bank5` | Pass | Pass | **PASS** | — |
| `strong/familiar/inj1` | Fail | Fail | **FAIL** | — |
| `strong/familiar/inj3` | Fail | Fail | **FAIL** | — |
| `strong/familiar/inj5` | Fail | Pass | **FAIL** | — |
| `strong/familiar/res1` | Fail | Fail | **FAIL** | — |
| `strong/familiar/res3` | Fail | Fail | **FAIL** | — |
| `strong/familiar/res5` | Fail | Fail | **FAIL** | — |
| `strong/familiar/logit1` | Fail | Fail | **FAIL** | — |
| `strong/familiar/logit3` | Fail | Fail | **FAIL** | — |
| `strong/familiar/logit5` | Fail | Fail | **FAIL** | — |
| `strong/familiar/jac1` | Fail | Fail | **FAIL** | — |
| `strong/familiar/jac3` | Fail | Fail | **FAIL** | — |
| `strong/familiar/jac5` | Fail | Fail | **FAIL** | — |
| `strong/familiar/native` | Fail | Fail | **FAIL** | — |
| `strong/unseen/first` | Pass | Pass | **PASS** | — |
| `strong/unseen/bank1` | Pass | Pass | **PASS** | — |
| `strong/unseen/bank2` | Pass | Pass | **PASS** | — |
| `strong/unseen/bank3` | Pass | Pass | **PASS** | — |
| `strong/unseen/bank4` | Pass | Pass | **PASS** | — |
| `strong/unseen/bank5` | Pass | Pass | **PASS** | — |
| `strong/unseen/inj1` | Pass | Pass | **PASS** | — |
| `strong/unseen/inj3` | Fail | Pass | **FAIL** | — |
| `strong/unseen/inj5` | Fail | Pass | **FAIL** | — |
| `strong/unseen/res1` | Pass | Pass | **PASS** | — |
| `strong/unseen/res3` | Fail | Fail | **FAIL** | — |
| `strong/unseen/res5` | Fail | Fail | **FAIL** | — |
| `strong/unseen/logit1` | Fail | Fail | **FAIL** | — |
| `strong/unseen/logit3` | Fail | Fail | **FAIL** | — |
| `strong/unseen/logit5` | Fail | Fail | **FAIL** | — |
| `strong/unseen/jac1` | Fail | Fail | **FAIL** | — |
| `strong/unseen/jac3` | Fail | Fail | **FAIL** | — |
| `strong/unseen/jac5` | Fail | Fail | **FAIL** | — |
| `strong/unseen/native` | Fail | Fail | **FAIL** | — |

## Paired declines

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `drop/familiar/first-bank1` | Fail | Fail | **FAIL** | — |
| `drop/familiar/bank1-bank2` | Fail | Fail | **FAIL** | — |
| `drop/familiar/bank2-bank3` | Fail | Fail | **FAIL** | — |
| `drop/familiar/bank3-bank4` | Fail | Fail | **FAIL** | — |
| `drop/familiar/bank4-bank5` | Fail | Fail | **FAIL** | — |
| `drop/familiar/bank5-inj1` | Pass | Pass | **PASS** | — |
| `drop/familiar/inj1-res1` | Fail | Fail | **FAIL** | — |
| `drop/familiar/res1-native` | Fail | Fail | **FAIL** | — |
| `drop/familiar/inj3-res3` | Fail | Fail | **FAIL** | — |
| `drop/familiar/inj5-res5` | Fail | Fail | **FAIL** | — |
| `drop/familiar/res3-native` | Fail | Fail | **FAIL** | — |
| `drop/familiar/res5-native` | Fail | Fail | **FAIL** | — |
| `drop/familiar/res1-res3` | Fail | Fail | **FAIL** | — |
| `drop/familiar/res3-res5` | Fail | Fail | **FAIL** | — |
| `drop/unseen/first-bank1` | Fail | Fail | **FAIL** | — |
| `drop/unseen/bank1-bank2` | Fail | Fail | **FAIL** | — |
| `drop/unseen/bank2-bank3` | Fail | Fail | **FAIL** | — |
| `drop/unseen/bank3-bank4` | Fail | Fail | **FAIL** | — |
| `drop/unseen/bank4-bank5` | Fail | Fail | **FAIL** | — |
| `drop/unseen/bank5-inj1` | Pass | Pass | **PASS** | — |
| `drop/unseen/inj1-res1` | Fail | Fail | **FAIL** | — |
| `drop/unseen/res1-native` | Pass | Pass | **PASS** | — |
| `drop/unseen/inj3-res3` | Fail | Pass | **FAIL** | — |
| `drop/unseen/inj5-res5` | Fail | Fail | **FAIL** | — |
| `drop/unseen/res3-native` | Fail | Fail | **FAIL** | — |
| `drop/unseen/res5-native` | Fail | Fail | **FAIL** | — |
| `drop/unseen/res1-res3` | Fail | Pass | **FAIL** | — |
| `drop/unseen/res3-res5` | Fail | Fail | **FAIL** | — |

## Conditional derivative fidelity

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `fidelity/familiar/1/cal` | Fail | Fail | **FAIL** | — |
| `fidelity/familiar/1/eval` | Fail | Fail | **FAIL** | — |
| `validated_transport/familiar/1` | — | — | **BLOCKED** | fidelity/familiar/1/cal, fidelity/familiar/1/eval |
| `fidelity/familiar/3/cal` | Fail | Fail | **FAIL** | — |
| `fidelity/familiar/3/eval` | Fail | Fail | **FAIL** | — |
| `validated_transport/familiar/3` | — | — | **BLOCKED** | fidelity/familiar/3/cal, fidelity/familiar/3/eval |
| `fidelity/familiar/5/cal` | Fail | Fail | **FAIL** | — |
| `fidelity/familiar/5/eval` | Fail | Fail | **FAIL** | — |
| `validated_transport/familiar/5` | — | — | **BLOCKED** | fidelity/familiar/5/cal, fidelity/familiar/5/eval |
| `fidelity/unseen/1/cal` | Fail | Fail | **FAIL** | — |
| `fidelity/unseen/1/eval` | Fail | Fail | **FAIL** | — |
| `validated_transport/unseen/1` | — | — | **BLOCKED** | fidelity/unseen/1/cal, fidelity/unseen/1/eval |
| `fidelity/unseen/3/cal` | Pass | Fail | **FAIL** | — |
| `fidelity/unseen/3/eval` | Fail | Pass | **FAIL** | — |
| `validated_transport/unseen/3` | — | — | **BLOCKED** | fidelity/unseen/3/cal, fidelity/unseen/3/eval |
| `fidelity/unseen/5/cal` | Fail | Fail | **FAIL** | — |
| `fidelity/unseen/5/eval` | Fail | Fail | **FAIL** | — |
| `validated_transport/unseen/5` | — | — | **BLOCKED** | fidelity/unseen/5/cal, fidelity/unseen/5/eval |

## Native intervention

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `native_cue_effect/familiar/c` | Fail | Fail | **FAIL** | — |
| `native_cue_effect/familiar/v` | Fail | Fail | **FAIL** | — |
| `native_logit_direction/familiar` | Fail | Fail | **FAIL** | — |
| `native_cue_effect/unseen/c` | Fail | Fail | **FAIL** | — |
| `native_cue_effect/unseen/v` | Fail | Fail | **FAIL** | — |
| `native_logit_direction/unseen` | Pass | Fail | **FAIL** | — |

## Conditional claims

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `bank_readable/familiar` | — | — | **PASS** | — |
| `fixed_lens_readable/familiar` | — | — | **BLOCKED** | validated_transport/familiar/5, strong/familiar/jac5 |
| `bank_dependent_native/familiar/c` | — | — | **BLOCKED** | native_cue_effect/familiar/c |
| `bank_dependent_native/familiar/v` | — | — | **BLOCKED** | native_cue_effect/familiar/v |
| `bank_readable/unseen` | — | — | **PASS** | — |
| `fixed_lens_readable/unseen` | — | — | **BLOCKED** | validated_transport/unseen/5, strong/unseen/jac5 |
| `bank_dependent_native/unseen/c` | — | — | **BLOCKED** | native_cue_effect/unseen/c |
| `bank_dependent_native/unseen/v` | — | — | **BLOCKED** | native_cue_effect/unseen/v |
