# Ordered numerical recall after reset

## From current roles to addresses

Use the frozen input embedding $k$ at the selected key and $r$ at the selected relation. These are current-chunk features. The selector may choose different token positions in different chunks. Once a position is selected, its address uses the lexical embedding without positional features. This makes the address invariant to relocation **conditional on selecting the same tokens**. It gives no guarantee of selector accuracy, synonym invariance or equivalence of different tokenizations.

For each seed, draw four matrices $G_0,\dots,G_3$ and a fifth matrix $H$ in that order from a private CPU PyTorch generator, seeded by 250100 plus the reader seed. Each is a $2048\times62$ matrix of independent standard normal draws. At ordinal $p\in\{0,1,2,3\}$ use

$$
b(r)_j =
\begin{cases}
+1 & (r^\top H)_j \ge 0,\\
-1 & (r^\top H)_j < 0,
\end{cases}
\quad
x_p = m_p\odot b(r)\odot(k^\top G_p),\qquad u_p=x_p/\|x_p\|_2.
$$

A degenerate or nonfinite address fails validation. Both arms share the random draws for a given seed. The shared arm sets every mask entry to one. Partitioned masks retain the half-open coordinate slices [0,16), [16,32), [32,47) and [47,62) respectively. Partitioned addresses at different ordinals are orthogonal. Within an ordinal their maximum span is 16 or 15. A stream dominated by single-token values can therefore crowd ordinal zero while leaving other partitions unused. Shared addresses can use the full 62-dimensional span at each ordinal but admit cross-ordinal interference. Neither construction guarantees collision-free key or relation binding. Their geometry is a controlled comparison under an identical per-stream budget.

## Values and end signal

For each observed value token $y_p$ in the selected span, compute the unit-bounded frozen direction $d_p=\mathrm{normalize}(D w_{y_p})$ by the [v2.4 observed-row path](../alignment-v2-4/geometry24.py). Here $D$ is the frozen final RMS multiplier and $w$ is a vocabulary row. The [native head derivation](../alignment-v2-4/MATH.md) gives the strict ordering condition. Introduce a last-coordinate target $t_p=+1$ at the selected span's end and $-1$ at earlier positions. The ridge target is

$$
v_p = [\sqrt{2048}\,d_p\,;\ t_p] \in \mathbb R^{2049}.
$$

The end coordinate consumes a separate output row. It never overwrites a direction component and does not enter the frozen vocabulary head. The value-token ID is available at STORE only. The current ordinal, key and relation suffice to form the next address. The end target derives from the estimated boundary in a deployed write. A wrong span can produce a perfectly retrieved but wrong end signal.

## Packed recursive ridge

Let $U$ contain past address columns, $Y$ their augmented targets and $\lambda=0.25$. The regularized least-squares objective is $\|Y-SU\|_F^2+\lambda\|S\|_F^2$. The normal equations give

$$
P=(\lambda I+UU^\top)^{-1},\qquad S=YU^\top P.
$$

Initialize $P=4I$ and $S=0$. Write each ordinal by [the inherited recurrence](../interference-v2-1/memory21.py) with fixed weight $\beta=1$. Sherman–Morrison applied to $P^{-1}+uu^\top$ and substitution into the normal equations give

$$
g={Pu\over 1+u^\top Pu},\quad P'=P-g u^\top P,\quad S'=S+(v-Su)g^\top.
$$

The implementation averages the two numerical triangles after each update and packs one triangle between calls. The packed stream contains $(2048+1)62 + 62(63)/2=128{,}991$ fp32 numbers, or **515,964 bytes**. The end row itself occupies 248 bytes. The saving from packing the symmetric inverse exceeds this addition. No text, ordinal history or side table survives in the core. A query-local cursor must be counted separately by its caller and reset at query boundaries. Expanded matrices and batched working tensors are transient. Each core additionally holds 2,539,520 frozen projection bytes, 248 mask bytes and 31,248 indexing bytes shared across streams, excluding the historical reader and Qwen. The two address families have identical allocation.

## Read, confidence and stopping

For each addressed output, $Su=[z\,;\ s]$ gives the native value input $z$ and signed end score $s$. The [inherited B_gate blend](../alignment-v2-4/reader24.py) uses $z$ and the current Qwen residual. When the memory is active, stop after emitting if $s>0$. The core computes a presence proxy $c=1-u^\top Pu$. For a fresh bank and unit address, $c=-3$. After a single matching write, $u^\top P'u=4/5$, $c=0.2$ and $S'u=0.8v$. Further writes subtract positive semidefinite terms from $P$ in exact arithmetic. A previously observed address therefore retains positive confidence, even if the corresponding value or end score has become unreliable. An unobserved address lying in a well-covered subspace can also have positive confidence. This is a measure of coverage, not a membership certificate.

The end row is a continuous regression estimate. Interference can cause a false or missed stop. Rewriting a shorter sequence does not erase later ordinal entries. A repeated address accumulates evidence from all its writes, including conflicting targets. Ridge regression alone does not implement revision.

## Offline geometry

For a row-normalized matrix $X$ of observed addresses, let $K=XX^\top$. The participation ratio $(\mathrm{tr}\,K)^2/\mathrm{tr}(K^2)$ measures effective rank in units of equally weighted orthogonal directions. Numerical rank counts singular values of $X$ above $\sigma_{\max}\,\max(\mathrm{shape}(X))\,\epsilon_{\rm fp32}$. The calculation uses double precision on recorded fp32 addresses. A collision is an unordered pair with $|K_{ij}|\ge0.9$, including strong anti-alignment. The separate near-identical count uses $K_{ij}\ge1-10^{-6}$. Repeated writes to the same numerical address count as pairs too. An empty matrix receives zero counts and rank by convention. These are descriptive diagnostics. Explicit address agreement and generated-sequence results are needed to assess retrieval.

[Implementation](address25.py) · [Synthetic normal-equation and geometry checks](test_address25.py)
