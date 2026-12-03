# Mutable numerical knowledge · v2.6.0

## Which observation should count?

The [v2.5 replacement audit](../ordered-v2-5/REVISION.md) reports 11/32 correct changed keys and 32/32 unchanged keys. The matched reverse order was absent. In the ideal equal-weight recurrence, collect every written address in $U$ and every augmented target in $V$. For any column permutation $\Pi$, both products that determine the fitted map are invariant.

$$
(U\Pi)(U\Pi)^\top=UU^\top,\qquad
(V\Pi)(U\Pi)^\top=VU^\top .
$$

In particular, writing $A$ then $B$ at a common address $u$ contributes $2uu^\top$ and $(v_A+v_B)u^\top$, exactly as in the reverse order. A deterministic read given that same state and query cannot answer both orders with different latest values. Finite precision can introduce small order effects. It supplies no reliable recency rule. A third write restoring $A$ makes majority and recency agree.

The candidate gives each resolved binding exactly one active sequence. A replacement discards the entire previous group. For two successful writes of distinct single targets at $u$, the orders leave different active columns. Holding all other columns fixed, the read difference at $u$ is

$$
(v_B-v_A)\,u^\top(\lambda I+UU^\top)^{-1}u,\qquad \lambda=0.25.
$$

The scalar is strictly positive for $u\ne 0$. Even so, a changed vector need not change the winning native token. At another query $q$, the multiplier becomes $u^\top(\lambda I+UU^\top)^{-1}q$, which can be nonzero. With length changes, the Gram matrix can change too. **Bitwise preservation of unrelated columns does not guarantee preservation of unrelated answers.** Both require testing.

## Same ridge fit for the same active set

Use the [frozen shared ordinal addresses and observed output directions](../ordered-v2-5/MATH.md). Each currently selected value token supplies a column $v_p=[\sqrt{2048}\,\mathrm{normalize}(D w_{y_p})\,;\,t_p]$, with $t_p=+1$ at the selected end and $-1$ otherwise. The current key and relation embeddings determine the address together with the ordinal. All statements about a binding assume the selector resolved the intended features.

For $N$ active ordinals write $U\in\mathbb R^{62\times N}$ and $V\in\mathbb R^{2049\times N}$. The implementation stores their transposes, one contiguous row per logical column. The unique minimizer of $\|V-SU\|_F^2+\lambda\|S\|_F^2$ satisfies $S(\lambda I+UU^\top)=VU^\top$. Put $P=(\lambda I+UU^\top)^{-1}$ and $G=U^\top U+\lambda I$. From $GU^\top=U^\top(\lambda I+UU^\top)$, the two forms of the read agree exactly in real arithmetic.

$$
Sq=VU^\top Pq=Vw,\qquad Gw=b,\quad b=U^\top q.
$$

The [implementation](bank26.py) factorizes $G$ transiently in fp64 using Cholesky and solves for $w$. It never computes an explicit inverse. Woodbury gives $P=\lambda^{-1}(I-UG^{-1}U^\top)$, so the historical confidence is

$$
c=1-\frac{q^\top q-b^\top w}{\lambda}.
$$

The empty output is zero, with $c=-3$ for a unit query. A single matching unit column gives $w=0.8$ and $c=0.2$. For unit columns, all eigenvalues of $G$ lie between $\lambda$ and $\lambda+\|U\|_F^2=\lambda+N$. Thus $\kappa_2(G)\le 1+4N\le245$ in the ideal normalization. The code validates norm error at most $10^{-4}$, giving the slightly looser bound $1+4N(1+10^{-4})^2$ on accepted fp32 inputs. This controls the conditioning of a regularized linear solve. It says nothing about class margins, native accuracy or sequence termination.

## Binding and transaction semantics

A 64-bit witness is BLAKE2b with an eight-byte output and personalization string IWT-2.6-binding. Its input is the selected key embedding followed by the selected relation embedding, each serialized as 2,048 little-endian fp32 coordinates. This deterministic numeric metadata can support linkage across queries. It offers no privacy guarantee. Recomputing it requires only the current selected features. There is no answer table keyed by this digest.

The packed state must contain contiguous unique binding groups, ordinals starting at zero and increasing by one within each group, exactly one positive end target at each group's last column, finite values, near-unit addresses and zero unused bytes. A pair of distinct columns with absolute cosine at least $1-10^{-6}$ is rejected as ambiguous, including strong anti-alignment at that threshold. The descriptive geometry separately counts pairs with absolute cosine at least 0.9 and reports the [v2.5 participation ratio](../ordered-v2-5/MATH.md). Exact agreement of every overlapping ordinal address is mandatory for same-witness revision. All incoming ordinals are checked against one another and against other existing ordinals, even those eligible for eviction. A digest conflict with different overlapping addresses is rejected. Identical selected features, or a simultaneous digest and exact address alias, cannot be distinguished by this design. A false selector match can therefore replace the wrong group.

STORE builds a fresh packed candidate, copying unrelated active columns unchanged and inserting the whole replacement at its old group position, or appending a new binding. DELETE requires the witness and original ordinal-zero address and compacts the surviving groups. Neither operation leaves inactive values or stale trailing addresses in the new payload. The candidate is revalidated before replacing the sole packed field. A rejected request leaves the previous tensor untouched. The API assumes serialized operation by one owner. It supplies no concurrent transaction or crash-recovery protocol.

The primary policy rejects a new binding or a growing replacement if $N-L_{\rm old}+L_{\rm new}>61$. A separate FIFO fixture opts into removing the oldest other **whole** binding until enough room exists. Replacements preserve their group position. This alternative can erase unrelated knowledge and has no standing as the primary result.

READ validates the state and requires a unique witness, requested ordinal and exact numerical address match. A well-covered missing address may have positive $c$. The [native interface](mutable26.py) requires both membership and $c>0$ to blend the 2,048-dimensional read with the current residual, or to honor the signed end prediction. Every output direction and end score comes from the solve over **all** active columns. Occupancy metadata never selects the value vector or issues a positive stop. Missing or ambiguous access suppresses intervention, leaving the ordinary model free to emit text. The cursor advances with actual emitted tokens and expires with the query.

## Byte ledger

| Persistent field | Encoding | Bytes |
|---|---|---:|
| Binding witnesses | 61 signed int64 | 488 |
| Addresses | 61 × 62 fp32 | 15,128 |
| Augmented targets, including end | 61 × 2,049 fp32 | 499,956 |
| Ordinals | 61 uint8 | 61 |
| Occupied columns | 1 uint8 | 1 |
| Explicit zero padding | 2 uint8 | 2 |
| **One packed bank** | **One fixed CPU uint8 tensor** | **515,636** |

The matrices consume 515,084 bytes. Metadata and padding consume 552 of the available 880 bytes. There are 328 bytes free under 515,964, or 327 if the one-byte query-local cursor is charged too. Group boundaries and lengths are implicit in the ordered ordinals. There is no second persistent index, age counter or retained factorization. A full bank can hold 61 singletons or 15 four-token facts plus one singleton. Allocator and interpreter overhead, temporary validation views, a second transactional payload, fp64 work arrays, current generated prefixes, model weights and offline batch caches are outside the serialized state. Process memory must therefore be measured separately. The dense dual solve takes $O(62N^2+N^3+2049N)$ arithmetic per queried ordinal, before validation and native generation.

## Model-free checks

[CPU tests](test_bank26.py) compare the dual solve with an independent 62-dimensional primal solve on every active column plus an unseen query at 0, 1, 4, 16, 32 and 61 slots. The fp64 comparisons use absolute and relative tolerances of $10^{-11}$ on the random vectors and $10^{-10}$ on a highly correlated full bank. A separate fixture checks the inherited fp32 recursive implementation on unchanged associations. Other checks cover order, bitwise reproducibility, rejected mutations, growth, shortening, deletion, coverage without membership, rejection at capacity and the explicit FIFO alternative. These are mechanism checks without model inference. Native expression and preservation remain empirical questions.
