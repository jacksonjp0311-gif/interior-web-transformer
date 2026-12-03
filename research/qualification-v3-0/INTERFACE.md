# Role recognition, transaction safety and stream state

The [interface](interface30.py) replaces the learned v2.5 role predictor with a fixed grammar. The v2.6 [active-set ridge bank](../mutable-v2-6/bank26.py), lexical address construction and observed output-row encoding are unchanged. This separates errors in parsing an admitted syntax from errors in expressing a retrieved vector. It also limits the evidence to explicitly supported constructions.

## What the parser knows

The shared grammar contains literal token sequences and role names. The parser receives the current chunk, this grammar and the operation type. It does not receive annotated positions, the desired answer, earlier chunks or the evaluation group. The selected key and relation each occupy one token. A complete STORE has one contiguous value of one to four tokens. Repetition is permitted. A READ or DELETE has no value span.

Marked inputs support both pairs of field vocabularies, either key–relation order, and the time marker before the value delimiter or after the value. The natural-language path matches the registered literal templates, including reordered fields and values. A syntactic literal cannot also fill a lexical role. The entire chunk must match exactly one pattern. Extra clauses, multiple requests, broken delimiters, unsupported variants and ambiguous parses fail closed. The explicitly ambiguous forms are rejection probes, never accepted request templates. This is controlled-language recognition. Performance on these forms cannot establish comprehension of arbitrary paraphrases.

## Why failing an update must affect future reads

A recognized STORE builds a private candidate and calls the original whole-binding replacement transaction. The original numerical bank is published only on success. Full-bank rejection remains the default policy. A successful shorter replacement removes all trailing ordinals. DELETE consumes a current question and requires the corresponding binding witness and ordinal-zero address.

A failed replacement in v2.6 could leave the old value readable as though it were current. Here the old packed bank remains byte-identical on rejection. A separate bitmap suppresses the affected binding. For a malformed span the parser can relax its length and content checks **only to identify a binding to suppress**. No value can enter the bank through that path. If attribution fails, all existing bindings become unavailable until individually rewritten or deleted, or until reset. Rejecting a new, attributable key that was never stored does not suppress unrelated facts. A rejected operation still returns an explicit failure status to its caller.

The bitmap marks each blocked binding at its ordinal-zero column. On compaction, suppression follows the embedding digest rather than the old column index. Multiple failed updates can therefore coexist. A successful rewrite or deletion clears the corresponding block. At READ the bank is checked for a matching digest, ordinal and exact address. Blocked bindings cannot be queried and their columns are excluded from the transient Cholesky solve for other queries. Thus a stale value cannot leak into another answer through ridge coupling. The effective set can shrink and change other predictions. Quarantine preserves occupied space and the old numerical material until the binding is repaired, deleted or reset. Quarantine is not erasure.

A usable read requires both membership and positive coverage confidence. The returned numerical value and signed stop signal come from the solve over admitted, unsuppressed columns. The controller separately decides whether to apply the read. The interface never selects an answer token, constrains the vocabulary or supplies a prefix. Missing, unparseable, blocked, structurally corrupt or incompatible requests have no usable memory contribution.

## Serialized state

| Field | Wire layout | Bytes |
|---|---|---:|
| Version and seed | Four-byte version and little-endian uint32 seed | 8 |
| Quarantine map | Little-endian uint64, at most 61 bits in use | 8 |
| Active bank | Original fixed packed fp32 data and metadata | 515,636 |
| Integrity digest | SHA-256 over the header followed by the bank | 32 |
| **Persistent total** | **One fixed binary frame** | **515,684** |
| Local generation cursor | One temporary byte, never serialized | 1 |

The frame leaves 280 bytes below the 515,964-byte ceiling, or 279 if the local cursor is charged. The bank itself contains 61 signed numerical embedding witnesses, addresses, augmented target vectors, ordinals, occupancy and padding. There is no persisted token list, query text, replay history or activation cache. Shared model, projections, grammar and fitted controller are separate deployment assets. The caller must verify those assets independently before loading the frame. The frame checks the reader seed and layout. Restoring a frame with a different grammar or model under the same seed is outside the contract.

Each operation checks the checksum and the packed structural invariants before accessing stored content. A bad frame raises an error on load. A corrupt live stream returns a failure status and cannot be serialized. Each stream owns its bank, header and checksum. Clones share read-only model and address parameters but copy the bank. Temporary candidate banks, solver workspace, serialization copies, interpreter overhead and generation prefixes contribute to working memory, outside the carried frame. The design assumes a single serialized owner per stream and does not implement concurrent transactions, authenticated storage, rollback detection or crash-safe file replacement.

## Verification scope

The [model-free tests](test_interface30.py) exercise complete parsing, repeated and relocated values, ambiguity, agreement with the inherited numerical bank, stale suppression after failed growth, recovery and deletion after compaction, unrelated-query isolation, byte counts, seeded round-trips, checksum corruption and malformed frames. These fixtures use a synthetic basis head. In-process round-trips cannot establish real process-restart performance. That claim requires an executed and verified restart stage.
