# v1.2.0 qualification decisions

Each primitive gate requires both independent input replications to pass. See the [frozen criteria](PROTOCOL.md) and [estimates, distributions and paired 95% intervals](summary.json). The labels below match the JSON keys. In the native and capacity sections, `c` denotes 32-way recall and `v` unrestricted recall.

## Writer observations and paired drops

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `writer/familiar/s1_input` | Pass | Pass | **PASS** | — |
| `writer/familiar/s1_deposit` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s1_bank` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s2_input` | Pass | Pass | **PASS** | — |
| `writer/familiar/s2_deposit` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s2_bank` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s3_input` | Pass | Pass | **PASS** | — |
| `writer/familiar/s3_deposit` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s3_bank` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s4_input` | Pass | Pass | **PASS** | — |
| `writer/familiar/s4_deposit` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s4_bank` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s5_input` | Pass | Pass | **PASS** | — |
| `writer/familiar/s5_deposit` | Fail | Fail | **FAIL** | — |
| `writer/familiar/s5_bank` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s1_input-s1_deposit` | Pass | Pass | **PASS** | — |
| `drop/familiar/s1_deposit-s1_bank` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s1_bank-s2_input` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s2_input-s2_deposit` | Pass | Pass | **PASS** | — |
| `drop/familiar/s2_deposit-s2_bank` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s2_bank-s3_input` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s3_input-s3_deposit` | Pass | Pass | **PASS** | — |
| `drop/familiar/s3_deposit-s3_bank` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s3_bank-s4_input` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s4_input-s4_deposit` | Pass | Pass | **PASS** | — |
| `drop/familiar/s4_deposit-s4_bank` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s4_bank-s5_input` | Fail | Fail | **FAIL** | — |
| `drop/familiar/s5_input-s5_deposit` | Pass | Pass | **PASS** | — |
| `drop/familiar/s5_deposit-s5_bank` | Fail | Fail | **FAIL** | — |
| `writer/unseen/s1_input` | Pass | Pass | **PASS** | — |
| `writer/unseen/s1_deposit` | Pass | Fail | **FAIL** | — |
| `writer/unseen/s1_bank` | Pass | Fail | **FAIL** | — |
| `writer/unseen/s2_input` | Pass | Pass | **PASS** | — |
| `writer/unseen/s2_deposit` | Pass | Pass | **PASS** | — |
| `writer/unseen/s2_bank` | Pass | Fail | **FAIL** | — |
| `writer/unseen/s3_input` | Pass | Pass | **PASS** | — |
| `writer/unseen/s3_deposit` | Pass | Fail | **FAIL** | — |
| `writer/unseen/s3_bank` | Pass | Pass | **PASS** | — |
| `writer/unseen/s4_input` | Pass | Pass | **PASS** | — |
| `writer/unseen/s4_deposit` | Fail | Fail | **FAIL** | — |
| `writer/unseen/s4_bank` | Fail | Pass | **FAIL** | — |
| `writer/unseen/s5_input` | Pass | Pass | **PASS** | — |
| `writer/unseen/s5_deposit` | Pass | Fail | **FAIL** | — |
| `writer/unseen/s5_bank` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s1_input-s1_deposit` | Pass | Pass | **PASS** | — |
| `drop/unseen/s1_deposit-s1_bank` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s1_bank-s2_input` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s2_input-s2_deposit` | Pass | Pass | **PASS** | — |
| `drop/unseen/s2_deposit-s2_bank` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s2_bank-s3_input` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s3_input-s3_deposit` | Pass | Pass | **PASS** | — |
| `drop/unseen/s3_deposit-s3_bank` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s3_bank-s4_input` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s4_input-s4_deposit` | Pass | Pass | **PASS** | — |
| `drop/unseen/s4_deposit-s4_bank` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s4_bank-s5_input` | Fail | Fail | **FAIL** | — |
| `drop/unseen/s5_input-s5_deposit` | Pass | Pass | **PASS** | — |
| `drop/unseen/s5_deposit-s5_bank` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s1_input` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s1_deposit` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s1_bank` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s2_input` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s2_deposit` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s2_bank` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s3_input` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s3_deposit` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s3_bank` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s4_input` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s4_deposit` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s4_bank` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s5_input` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s5_deposit` | Fail | Fail | **FAIL** | — |
| `familiar_advantage/s5_bank` | Fail | Fail | **FAIL** | — |

## Original grammar, transfer and native recall

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `original_grammar` | Pass | Pass | **PASS** | — |
| `enrolled/familiar` | Fail | Fail | **FAIL** | — |
| `no_enrollment/familiar` | Fail | Fail | **FAIL** | — |
| `native/familiar/c` | Fail | Fail | **FAIL** | — |
| `intact/familiar/c` | Pass | Pass | **PASS** | — |
| `native/familiar/v` | Fail | Fail | **FAIL** | — |
| `intact/familiar/v` | Pass | Pass | **PASS** | — |
| `enrolled/unseen` | Fail | Fail | **FAIL** | — |
| `no_enrollment/unseen` | Fail | Fail | **FAIL** | — |
| `native/unseen/c` | Fail | Fail | **FAIL** | — |
| `intact/unseen/c` | Pass | Pass | **PASS** | — |
| `native/unseen/v` | Fail | Fail | **FAIL** | — |
| `intact/unseen/v` | Pass | Pass | **PASS** | — |

## MQAR dictionary and capacity

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `dictionary/mqar2` | Pass | Pass | **PASS** | — |
| `capacity/2/d0/web16/c` | Fail | Fail | **FAIL** | — |
| `capacity/2/d0/web16/v` | Fail | Fail | **FAIL** | — |
| `capacity/2/d0/web64/c` | Fail | Fail | **FAIL** | — |
| `capacity/2/d0/web64/v` | Fail | Fail | **FAIL** | — |
| `capacity/2/d1/web16/c` | Fail | Fail | **FAIL** | — |
| `capacity/2/d1/web16/v` | Fail | Fail | **FAIL** | — |
| `capacity/2/d1/web64/c` | Fail | Fail | **FAIL** | — |
| `capacity/2/d1/web64/v` | Fail | Fail | **FAIL** | — |
| `dictionary/mqar4` | Pass | Pass | **PASS** | — |
| `capacity/4/d0/web16/c` | Fail | Fail | **FAIL** | — |
| `capacity/4/d0/web16/v` | Fail | Fail | **FAIL** | — |
| `capacity/4/d0/web64/c` | Fail | Fail | **FAIL** | — |
| `capacity/4/d0/web64/v` | Fail | Fail | **FAIL** | — |
| `capacity/4/d1/web16/c` | Fail | Fail | **FAIL** | — |
| `capacity/4/d1/web16/v` | Fail | Fail | **FAIL** | — |
| `capacity/4/d1/web64/c` | Fail | Fail | **FAIL** | — |
| `capacity/4/d1/web64/v` | Fail | Fail | **FAIL** | — |

## Language, latency and persistent memory

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `language_quality/reset` | Fail | Fail | **FAIL** | — |
| `language_latency/reset` | Pass | Pass | **PASS** | — |
| `language_quality/intact` | Fail | Fail | **FAIL** | — |
| `language_latency/intact` | Fail | Fail | **FAIL** | — |
| `language_carry_bytes` | Fail | Fail | **FAIL** | — |

## Dependent claims

| Gate | A | B | Decision | Unmet prerequisites |
|---|:---:|:---:|:---:|---|
| `transferable_packet_recall` | — | — | **BLOCKED** | `no_enrollment/familiar`, `no_enrollment/unseen` |
| `native_transfer` | — | — | **BLOCKED** | `transferable_packet_recall`, `native/familiar/c`, `native/unseen/c`, `native/familiar/v`, `native/unseen/v` |
| `capacity_across_grid` | — | — | **BLOCKED** | `capacity/2/d0/web16/c`, `capacity/2/d0/web16/v`, `capacity/2/d0/web64/c`, `capacity/2/d0/web64/v`, `capacity/2/d1/web16/c`, `capacity/2/d1/web16/v`, `capacity/2/d1/web64/c`, `capacity/2/d1/web64/v`, `capacity/4/d0/web16/c`, `capacity/4/d0/web16/v`, `capacity/4/d0/web64/c`, `capacity/4/d0/web64/v`, `capacity/4/d1/web16/c`, `capacity/4/d1/web16/v`, `capacity/4/d1/web64/c`, `capacity/4/d1/web64/v` |
| `practical_utility` | — | — | **BLOCKED** | `native_transfer`, `capacity_across_grid`, `language_quality/reset`, `language_quality/intact`, `language_latency/intact`, `language_carry_bytes` |
