# All registered decisions

The archive contains 249 decisions. 72 blocked, 151 fail, 26 pass.

Each primary rescue compares a magnitude-matched intervention to magnitude-matched ordinary injection. Raw-scale decisions describe sensitivity to intervention size. Both replication votes must pass in the same domain. A blocked claim lists each unmet prerequisite. [Decision rules](PROTOCOL.md) · [All point estimates and intervals](summary.json)

## Controls

| Decision | A | B | Status | Unmet prerequisites |
|---|---|---|---|---|
| `original_grammar` | Pass | Pass | **PASS** | — |

## Familiar

| Decision | A | B | Status | Unmet prerequisites |
|---|---|---|---|---|
| `first_control/familiar` | Pass | Pass | **PASS** | — |
| `strong/familiar/first` | Pass | Pass | **PASS** | — |
| `strong/familiar/pre` | Pass | Pass | **PASS** | — |
| `strong/familiar/write_logits` | Fail | Fail | **FAIL** | — |
| `strong/familiar/mask` | Fail | Fail | **FAIL** | — |
| `strong/familiar/write_weights` | Fail | Fail | **FAIL** | — |
| `strong/familiar/deposit` | Fail | Fail | **FAIL** | — |
| `strong/familiar/post` | Pass | Pass | **PASS** | — |
| `strong/familiar/read_logits` | Fail | Fail | **FAIL** | — |
| `strong/familiar/alpha` | Fail | Fail | **FAIL** | — |
| `strong/familiar/mix` | Pass | Pass | **PASS** | — |
| `strong/familiar/projected` | Fail | Fail | **FAIL** | — |
| `strong/familiar/injected` | Fail | Fail | **FAIL** | — |
| `strong/familiar/residual` | Fail | Fail | **FAIL** | — |
| `drop/familiar/pre-post` | Fail | Fail | **FAIL** | — |
| `drop/familiar/post-mix` | Fail | Fail | **FAIL** | — |
| `drop/familiar/mix-projected` | Pass | Pass | **PASS** | — |
| `drop/familiar/projected-injected` | Fail | Fail | **FAIL** | — |
| `drop/familiar/injected-residual` | Fail | Fail | **FAIL** | — |
| `drop/familiar/pre-injected` | Pass | Pass | **PASS** | — |
| `delay_bank/familiar/d0` | Pass | Pass | **PASS** | — |
| `delay_bank/familiar/frozen2` | Pass | Pass | **PASS** | — |
| `delay_bank/familiar/update2` | Fail | Fail | **FAIL** | — |
| `baseline_reproduced/familiar` | — | — | **PASS** | — |
| `native_bank/familiar/ordinary_raw/c` | Fail | Fail | **FAIL** | — |
| `native_bank/familiar/ordinary_raw/v` | Fail | Fail | **FAIL** | — |
| `native_bank/familiar/ordinary_matched/c` | Fail | Fail | **FAIL** | — |
| `native_bank/familiar/ordinary_matched/v` | Fail | Fail | **FAIL** | — |
| `reader_gain/familiar/shared_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/shared_raw` | — | — | **BLOCKED** | `reader_gain/familiar/shared_raw` |
| `native_bank/familiar/shared_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/shared_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/shared_raw/c` | — | — | **BLOCKED** | `native_bank/familiar/shared_raw/c`, `native_gain/familiar/shared_raw/c` |
| `native_bank/familiar/shared_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/shared_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/shared_raw/v` | — | — | **BLOCKED** | `native_bank/familiar/shared_raw/v`, `native_gain/familiar/shared_raw/v` |
| `reader_gain/familiar/shared_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/shared_matched` | — | — | **BLOCKED** | `reader_gain/familiar/shared_matched` |
| `native_bank/familiar/shared_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/shared_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/shared_matched/c` | — | — | **BLOCKED** | `native_bank/familiar/shared_matched/c`, `native_gain/familiar/shared_matched/c` |
| `native_bank/familiar/shared_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/shared_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/shared_matched/v` | — | — | **BLOCKED** | `native_bank/familiar/shared_matched/v`, `native_gain/familiar/shared_matched/v` |
| `reader_gain/familiar/uniform_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/uniform_raw` | — | — | **BLOCKED** | `reader_gain/familiar/uniform_raw` |
| `native_bank/familiar/uniform_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/uniform_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/uniform_raw/c` | — | — | **BLOCKED** | `native_bank/familiar/uniform_raw/c`, `native_gain/familiar/uniform_raw/c` |
| `native_bank/familiar/uniform_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/uniform_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/uniform_raw/v` | — | — | **BLOCKED** | `native_bank/familiar/uniform_raw/v`, `native_gain/familiar/uniform_raw/v` |
| `reader_gain/familiar/uniform_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/uniform_matched` | — | — | **BLOCKED** | `reader_gain/familiar/uniform_matched` |
| `native_bank/familiar/uniform_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/uniform_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/uniform_matched/c` | — | — | **BLOCKED** | `native_bank/familiar/uniform_matched/c`, `native_gain/familiar/uniform_matched/c` |
| `native_bank/familiar/uniform_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/uniform_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/uniform_matched/v` | — | — | **BLOCKED** | `native_bank/familiar/uniform_matched/v`, `native_gain/familiar/uniform_matched/v` |
| `reader_gain/familiar/oracle_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/oracle_raw` | — | — | **BLOCKED** | `reader_gain/familiar/oracle_raw` |
| `native_bank/familiar/oracle_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/oracle_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/oracle_raw/c` | — | — | **BLOCKED** | `native_bank/familiar/oracle_raw/c`, `native_gain/familiar/oracle_raw/c` |
| `native_bank/familiar/oracle_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/oracle_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/oracle_raw/v` | — | — | **BLOCKED** | `native_bank/familiar/oracle_raw/v`, `native_gain/familiar/oracle_raw/v` |
| `reader_gain/familiar/oracle_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/oracle_matched` | — | — | **BLOCKED** | `reader_gain/familiar/oracle_matched` |
| `native_bank/familiar/oracle_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/oracle_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/oracle_matched/c` | — | — | **BLOCKED** | `native_bank/familiar/oracle_matched/c`, `native_gain/familiar/oracle_matched/c` |
| `native_bank/familiar/oracle_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/oracle_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/oracle_matched/v` | — | — | **BLOCKED** | `native_bank/familiar/oracle_matched/v`, `native_gain/familiar/oracle_matched/v` |
| `reader_gain/familiar/no_write_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/no_write_raw` | — | — | **BLOCKED** | `reader_gain/familiar/no_write_raw` |
| `native_bank/familiar/no_write_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/no_write_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/no_write_raw/c` | — | — | **BLOCKED** | `native_bank/familiar/no_write_raw/c`, `native_gain/familiar/no_write_raw/c` |
| `native_bank/familiar/no_write_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/no_write_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/no_write_raw/v` | — | — | **BLOCKED** | `native_bank/familiar/no_write_raw/v`, `native_gain/familiar/no_write_raw/v` |
| `reader_gain/familiar/no_write_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/no_write_matched` | — | — | **BLOCKED** | `reader_gain/familiar/no_write_matched` |
| `native_bank/familiar/no_write_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/no_write_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/no_write_matched/c` | — | — | **BLOCKED** | `native_bank/familiar/no_write_matched/c`, `native_gain/familiar/no_write_matched/c` |
| `native_bank/familiar/no_write_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/no_write_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/no_write_matched/v` | — | — | **BLOCKED** | `native_bank/familiar/no_write_matched/v`, `native_gain/familiar/no_write_matched/v` |
| `reader_gain/familiar/identity_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/identity_raw` | — | — | **BLOCKED** | `reader_gain/familiar/identity_raw` |
| `native_bank/familiar/identity_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/identity_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/identity_raw/c` | — | — | **BLOCKED** | `native_bank/familiar/identity_raw/c`, `native_gain/familiar/identity_raw/c` |
| `native_bank/familiar/identity_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/identity_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/identity_raw/v` | — | — | **BLOCKED** | `native_bank/familiar/identity_raw/v`, `native_gain/familiar/identity_raw/v` |
| `reader_gain/familiar/identity_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/identity_matched` | — | — | **BLOCKED** | `reader_gain/familiar/identity_matched` |
| `native_bank/familiar/identity_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/identity_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/identity_matched/c` | — | — | **BLOCKED** | `native_bank/familiar/identity_matched/c`, `native_gain/familiar/identity_matched/c` |
| `native_bank/familiar/identity_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/identity_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/identity_matched/v` | — | — | **BLOCKED** | `native_bank/familiar/identity_matched/v`, `native_gain/familiar/identity_matched/v` |
| `reader_gain/familiar/patch_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/patch_raw` | — | — | **BLOCKED** | `reader_gain/familiar/patch_raw` |
| `native_bank/familiar/patch_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/patch_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/patch_raw/c` | — | — | **BLOCKED** | `native_bank/familiar/patch_raw/c`, `native_gain/familiar/patch_raw/c` |
| `native_bank/familiar/patch_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/patch_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/patch_raw/v` | — | — | **BLOCKED** | `native_bank/familiar/patch_raw/v`, `native_gain/familiar/patch_raw/v` |
| `reader_gain/familiar/patch_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/familiar/patch_matched` | — | — | **BLOCKED** | `reader_gain/familiar/patch_matched` |
| `native_bank/familiar/patch_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/patch_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/patch_matched/c` | — | — | **BLOCKED** | `native_bank/familiar/patch_matched/c`, `native_gain/familiar/patch_matched/c` |
| `native_bank/familiar/patch_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/familiar/patch_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/familiar/patch_matched/v` | — | — | **BLOCKED** | `native_bank/familiar/patch_matched/v`, `native_gain/familiar/patch_matched/v` |

## Unseen

| Decision | A | B | Status | Unmet prerequisites |
|---|---|---|---|---|
| `first_control/unseen` | Pass | Pass | **PASS** | — |
| `strong/unseen/first` | Pass | Pass | **PASS** | — |
| `strong/unseen/pre` | Pass | Pass | **PASS** | — |
| `strong/unseen/write_logits` | Fail | Fail | **FAIL** | — |
| `strong/unseen/mask` | Fail | Fail | **FAIL** | — |
| `strong/unseen/write_weights` | Fail | Fail | **FAIL** | — |
| `strong/unseen/deposit` | Fail | Fail | **FAIL** | — |
| `strong/unseen/post` | Pass | Pass | **PASS** | — |
| `strong/unseen/read_logits` | Pass | Pass | **PASS** | — |
| `strong/unseen/alpha` | Pass | Pass | **PASS** | — |
| `strong/unseen/mix` | Pass | Pass | **PASS** | — |
| `strong/unseen/projected` | Pass | Pass | **PASS** | — |
| `strong/unseen/injected` | Pass | Pass | **PASS** | — |
| `strong/unseen/residual` | Pass | Pass | **PASS** | — |
| `drop/unseen/pre-post` | Fail | Fail | **FAIL** | — |
| `drop/unseen/post-mix` | Fail | Fail | **FAIL** | — |
| `drop/unseen/mix-projected` | Pass | Pass | **PASS** | — |
| `drop/unseen/projected-injected` | Fail | Fail | **FAIL** | — |
| `drop/unseen/injected-residual` | Fail | Fail | **FAIL** | — |
| `drop/unseen/pre-injected` | Pass | Pass | **PASS** | — |
| `delay_bank/unseen/d0` | Pass | Pass | **PASS** | — |
| `delay_bank/unseen/frozen2` | Pass | Pass | **PASS** | — |
| `delay_bank/unseen/update2` | Pass | Fail | **FAIL** | — |
| `baseline_reproduced/unseen` | — | — | **PASS** | — |
| `native_bank/unseen/ordinary_raw/c` | Fail | Fail | **FAIL** | — |
| `native_bank/unseen/ordinary_raw/v` | Fail | Fail | **FAIL** | — |
| `native_bank/unseen/ordinary_matched/c` | Fail | Fail | **FAIL** | — |
| `native_bank/unseen/ordinary_matched/v` | Fail | Fail | **FAIL** | — |
| `reader_gain/unseen/shared_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/shared_raw` | — | — | **BLOCKED** | `reader_gain/unseen/shared_raw` |
| `native_bank/unseen/shared_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/shared_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/shared_raw/c` | — | — | **BLOCKED** | `native_bank/unseen/shared_raw/c`, `native_gain/unseen/shared_raw/c` |
| `native_bank/unseen/shared_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/shared_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/shared_raw/v` | — | — | **BLOCKED** | `native_bank/unseen/shared_raw/v`, `native_gain/unseen/shared_raw/v` |
| `reader_gain/unseen/shared_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/shared_matched` | — | — | **BLOCKED** | `reader_gain/unseen/shared_matched` |
| `native_bank/unseen/shared_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/shared_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/shared_matched/c` | — | — | **BLOCKED** | `native_bank/unseen/shared_matched/c`, `native_gain/unseen/shared_matched/c` |
| `native_bank/unseen/shared_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/shared_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/shared_matched/v` | — | — | **BLOCKED** | `native_bank/unseen/shared_matched/v`, `native_gain/unseen/shared_matched/v` |
| `reader_gain/unseen/uniform_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/uniform_raw` | — | — | **BLOCKED** | `reader_gain/unseen/uniform_raw` |
| `native_bank/unseen/uniform_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/uniform_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/uniform_raw/c` | — | — | **BLOCKED** | `native_bank/unseen/uniform_raw/c`, `native_gain/unseen/uniform_raw/c` |
| `native_bank/unseen/uniform_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/uniform_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/uniform_raw/v` | — | — | **BLOCKED** | `native_bank/unseen/uniform_raw/v`, `native_gain/unseen/uniform_raw/v` |
| `reader_gain/unseen/uniform_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/uniform_matched` | — | — | **BLOCKED** | `reader_gain/unseen/uniform_matched` |
| `native_bank/unseen/uniform_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/uniform_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/uniform_matched/c` | — | — | **BLOCKED** | `native_bank/unseen/uniform_matched/c`, `native_gain/unseen/uniform_matched/c` |
| `native_bank/unseen/uniform_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/uniform_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/uniform_matched/v` | — | — | **BLOCKED** | `native_bank/unseen/uniform_matched/v`, `native_gain/unseen/uniform_matched/v` |
| `reader_gain/unseen/oracle_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/oracle_raw` | — | — | **BLOCKED** | `reader_gain/unseen/oracle_raw` |
| `native_bank/unseen/oracle_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/oracle_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/oracle_raw/c` | — | — | **BLOCKED** | `native_bank/unseen/oracle_raw/c`, `native_gain/unseen/oracle_raw/c` |
| `native_bank/unseen/oracle_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/oracle_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/oracle_raw/v` | — | — | **BLOCKED** | `native_bank/unseen/oracle_raw/v`, `native_gain/unseen/oracle_raw/v` |
| `reader_gain/unseen/oracle_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/oracle_matched` | — | — | **BLOCKED** | `reader_gain/unseen/oracle_matched` |
| `native_bank/unseen/oracle_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/oracle_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/oracle_matched/c` | — | — | **BLOCKED** | `native_bank/unseen/oracle_matched/c`, `native_gain/unseen/oracle_matched/c` |
| `native_bank/unseen/oracle_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/oracle_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/oracle_matched/v` | — | — | **BLOCKED** | `native_bank/unseen/oracle_matched/v`, `native_gain/unseen/oracle_matched/v` |
| `reader_gain/unseen/no_write_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/no_write_raw` | — | — | **BLOCKED** | `reader_gain/unseen/no_write_raw` |
| `native_bank/unseen/no_write_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/no_write_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/no_write_raw/c` | — | — | **BLOCKED** | `native_bank/unseen/no_write_raw/c`, `native_gain/unseen/no_write_raw/c` |
| `native_bank/unseen/no_write_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/no_write_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/no_write_raw/v` | — | — | **BLOCKED** | `native_bank/unseen/no_write_raw/v`, `native_gain/unseen/no_write_raw/v` |
| `reader_gain/unseen/no_write_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/no_write_matched` | — | — | **BLOCKED** | `reader_gain/unseen/no_write_matched` |
| `native_bank/unseen/no_write_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/no_write_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/no_write_matched/c` | — | — | **BLOCKED** | `native_bank/unseen/no_write_matched/c`, `native_gain/unseen/no_write_matched/c` |
| `native_bank/unseen/no_write_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/no_write_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/no_write_matched/v` | — | — | **BLOCKED** | `native_bank/unseen/no_write_matched/v`, `native_gain/unseen/no_write_matched/v` |
| `reader_gain/unseen/identity_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/identity_raw` | — | — | **BLOCKED** | `reader_gain/unseen/identity_raw` |
| `native_bank/unseen/identity_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/identity_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/identity_raw/c` | — | — | **BLOCKED** | `native_bank/unseen/identity_raw/c`, `native_gain/unseen/identity_raw/c` |
| `native_bank/unseen/identity_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/identity_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/identity_raw/v` | — | — | **BLOCKED** | `native_bank/unseen/identity_raw/v`, `native_gain/unseen/identity_raw/v` |
| `reader_gain/unseen/identity_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/identity_matched` | — | — | **BLOCKED** | `reader_gain/unseen/identity_matched` |
| `native_bank/unseen/identity_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/identity_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/identity_matched/c` | — | — | **BLOCKED** | `native_bank/unseen/identity_matched/c`, `native_gain/unseen/identity_matched/c` |
| `native_bank/unseen/identity_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/identity_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/identity_matched/v` | — | — | **BLOCKED** | `native_bank/unseen/identity_matched/v`, `native_gain/unseen/identity_matched/v` |
| `reader_gain/unseen/patch_raw` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/patch_raw` | — | — | **BLOCKED** | `reader_gain/unseen/patch_raw` |
| `native_bank/unseen/patch_raw/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/patch_raw/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/patch_raw/c` | — | — | **BLOCKED** | `native_bank/unseen/patch_raw/c`, `native_gain/unseen/patch_raw/c` |
| `native_bank/unseen/patch_raw/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/patch_raw/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/patch_raw/v` | — | — | **BLOCKED** | `native_bank/unseen/patch_raw/v`, `native_gain/unseen/patch_raw/v` |
| `reader_gain/unseen/patch_matched` | Fail | Fail | **FAIL** | — |
| `reader_rescue/unseen/patch_matched` | — | — | **BLOCKED** | `reader_gain/unseen/patch_matched` |
| `native_bank/unseen/patch_matched/c` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/patch_matched/c` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/patch_matched/c` | — | — | **BLOCKED** | `native_bank/unseen/patch_matched/c`, `native_gain/unseen/patch_matched/c` |
| `native_bank/unseen/patch_matched/v` | Fail | Fail | **FAIL** | — |
| `native_gain/unseen/patch_matched/v` | Fail | Fail | **FAIL** | — |
| `native_rescue/unseen/patch_matched/v` | — | — | **BLOCKED** | `native_bank/unseen/patch_matched/v`, `native_gain/unseen/patch_matched/v` |
