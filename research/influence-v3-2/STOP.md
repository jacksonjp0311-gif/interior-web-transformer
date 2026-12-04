# v3.2 · Why an isolated singleton can overrun at full load

The [v3.1 historical recount](termination32.py) checks all 488 full-load visits per reader against the original questions, assignments, singleton targets and 61 successful transactions per snapshot. Both readers saw exactly the same signed end read and raw winner for every question. All 488 raw first winners were correct in each arm. Ten visits produced a negative end signal after the first emission. Every later read on these visits was missing and inactive. Both readers continued to the four-token cap. B_gate’s first winner was correct on all ten. The v3.0 reader’s first winner was correct on one of the ten.

## Reconstruction from the archived ridge solve

Let $U$ be the matrix of active column addresses, $G=U^\top U$ and $H=(G+0.25I)^{-1}G$. For a stored query $q=Ue_i$, the coefficient vector is $He_i$. With one token in every association, every stored end component is $+1$. The recovered stop is therefore

$$
s_i = \mathbf{1}^\top He_i = H_{ii}+\sum_{j\ne i}H_{ji}.
$$

The [frozen solver](../mutable-v2-6/bank26.py) logs confidence $c_i=1-q^\top(UU^\top+0.25I)^{-1}q=1-H_{ii}$. Thus the archived confidence and signed stop suffice to reconstruct the self term $1-c_i$ and aggregate cross term $s_i-(1-c_i)$. No per-column attribution follows from these two scalars. The solver uses Cholesky. The inverse above denotes a mathematical operator.

| Panel | Seed | Zero-based question | Self | Cross | Signed end |
|---|---:|---:|---:|---:|---:|
| A | 201 | 3 | 0.61073 | −0.68602 | −0.07530 |
| A | 201 | 45 | 0.58637 | −0.76812 | −0.18176 |
| A | 202 | 22 | 0.55854 | −0.60579 | −0.04725 |
| A | 202 | 40 | 0.62069 | −0.76084 | −0.14016 |
| B | 201 | 60 | 0.56002 | −0.62800 | −0.06799 |

The reciprocal assignment changes values but retains addresses and positive end markers. Each row therefore occurred twice. These are five affected address–seed combinations in two nested pools. The aggregate cross term outweighed the positive self term in every case. A positive semidefinite smoother need not have nonnegative row sums. A [software fixture](test_termination32.py) reproduces the effect with four orthonormal rows and a fifth row equal to minus half their sum. Its fifth self and cross terms are $4/9$ and $-8/9$, respectively, with all end markers positive.

A retrospective rule that ends these singletons after the valid first emission would yield 488/488 for B_gate and 169/488 for v3.0, compared with 478/488 and 168/488 archived. These numbers derive from first winners in the old traces. They do not establish prospective performance, and the replacement rule below receives no singleton label.

## Structural stopping

The active bank already checks that each binding has ordinal slots contiguous from zero, with no gap or duplicate. Replacements drop stale tails. On an active read at ordinal $p$, the candidate checks the **same current query** at ordinal $p+1$ with the [unchanged checked read](../qualification-v3-0/interface30.py). Continue only if the next ordinal exists, passes membership, integrity and confidence checks and belongs to an unsuppressed binding. Otherwise terminate. Ordinal three always terminates. Inactive current reads have no stop signal and never receive positive credit on an abstained request.

The stop rule discards the lookahead value. No historical text, answer ID, desired length or earlier token is needed. This uses an existing structural signal in the numerical state. A rejected or ambiguous next read can truncate a value and must count as a failure. There are zero additional carried bytes and up to one extra checked read per active step before the cap. A present next ordinal can require a second transient solve. The structural rule changes neither the numerical bank nor the expression reader. The original readers retain their signed-channel stop for baseline comparison.

## Matched ordered-load check

Each fresh panel reuses its own 61 singleton competitor codes in a separate ordered stress schedule. At 8 slots the lengths are (1, 3, 4). At 32 slots repeat (1, 3, 4, 2) three times and append 2. At 61 slots repeat that cycle six times and append 1. This gives 3, 13 and 25 facts per assignment, respectively. Each load has two independently populated donor assignments with identical query tokens, different answers, repeated tokens and some shared prefixes. Assignment one rotates the code pool by 23 positions before introducing repetitions and shared prefixes. All 82 resulting questions per reader, panel and seed are evaluated with free prefixes.

The scorer reconstructs questions and labels, checks legal termination and reset parity, and measures exact answers, raw matches, on-time end signals, cap-only exits, premature stops, overruns, swaps and disabled/reset hits at each load and length. Ending on the four-token cap is distinguished from a positive stop at the target length. The layouts share one pool per panel, so the 82 visits are dependent. Their counts cannot provide independent per-row uncertainty or establish general capacity. Run the archive recount from this directory with **python -B termination32.py**. It requires no checkpoint.
