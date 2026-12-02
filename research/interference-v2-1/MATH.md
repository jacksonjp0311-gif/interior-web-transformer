# Writer and readout comparisons

Every writer receives the same features from the frozen current-chunk decoder. The STORE key uses the identifier position and the value uses the last position of the current fact. A READ receives the current query features and its pre-normalization final residual $h$. The only carried data is one owned fp32 tensor per stream. The frozen output RMS normalization and all vocabulary rows receive the resulting residual. [v2.0 feature definition](../associative-v2/RUNTIME.md) · [Implementation](memory21.py)

## Additive control and cumulative attenuation

The unchanged writer has unit address $k$, value norm at most $\sqrt{H}$, sigmoid confidence $\beta$ and Frobenius cap $C=4\sqrt H$. Let $\alpha_t=\min(1,C/\max(\|S_{t-1}+\beta_tv_tk_t^\top\|_F,10^{-8}))$. Since $C>10^{-8}$, the denominator floor only affects the expression inside the inactive cap. With zero initialization the committed matrix and its read are

$$
S_T=\sum_{i=1}^T \beta_i\left(\prod_{t=i}^T\alpha_t\right)v_i k_i^\top,
\qquad
S_Tu=\sum_{i=1}^T\beta_i\left(\prod_{t=i}^T\alpha_t\right)v_i(k_i^\top u).
$$

The contribution already committed at step $i$ is multiplied by $\prod_{t=i+1}^T\alpha_t$ thereafter. The insertion-time cap $\alpha_i$ also enters the coefficient of the raw deposit. An unrelated orthogonal write can activate the global cap and shrink an earlier binding. The read overlap $k_i^\top u$ and the write overlap $k_i^\top k_j$ answer different questions. A traced write returns its actual address, $\beta$, global $\alpha$ and any local scale for external measurement. This scoring trace stays outside the deployed stream. [Original writer](../associative-v2/memory20.py) · [Coefficient replay and parity tests](test_memory21.py)

## Selective local replacement

For a unit address $k$, let $p=Sk$ and $S_\perp=S-pk^\top$. Then $S_\perp k=0$. A proposed local replacement $w=p+\beta(v-p)$ preserves directions orthogonal to $k$. To respect the Frobenius budget, the remaining length is $L=(C^2-\|S_\perp\|_F^2)_+^{1/2}$. Clip $w$ to this ball as $\hat w=w\min(1,L/\max(\|w\|_2,10^{-8}))$. Commit

$$ S'=S+(\hat w-p)k^\top. $$

In exact arithmetic $\|S'\|_F^2=\|S_\perp\|_F^2+\|\hat w\|^2\le C^2$ when the incoming state is feasible. For $k^\top u=0$, $S'u=Su$. A zero confidence causes an exact no-op. For a repeated key with $\beta=1$, the new local value replaces the previous one up to the available radius. A saturated orthogonal subspace can leave zero room for a new key. Small address overlaps can still change earlier reads. The returned local clip scale describes only this addressed action. [Local update](memory21.py) · [Saturated, orthogonal and repeated-key tests](test_memory21.py)

## Weighted recursive ridge

For $K=62$ and $\lambda=0.25$, minimize $\sum_i\beta_i\|v_i-Sk_i\|_2^2+\lambda\|S\|_F^2$. The normal equations give $A=\lambda I+\sum_i\beta_i k_i k_i^\top$, $T=\sum_i\beta_i v_i k_i^\top$ and $S=TA^{-1}$. For finite $\beta_i\ge 0$, $A$ is positive definite. Write $P=A^{-1}$. Sherman–Morrison on $A+\beta kk^\top$ gives

$$
g=\frac{\beta Pk}{1+\beta k^\top Pk},\qquad
P'=P-gk^\top P,\qquad
S'=S+(v-Sk)g^\top.
$$

The $S'$ formula follows from $(T+\beta vk^\top)P'$ using $TP=S$ and $\beta k^\top P'=g^\top$. The implementation initializes $(S,P)=(0,4I)$, computes $Pk$ once and symmetrizes each covariance update to remove floating-point skew. Inputs use bounded contextual values and a sigmoid confidence. The implementation checks confidence, the denominator and the resulting state for finite values. It applies no global matrix rescaling. The exact inverse obeys $\|P\|_2\le1/\lambda$. The regularized objective also gives $\lambda\|S\|_F^2\le\sum_i\beta_i\|v_i\|^2$ by comparison with $S=0$. This bound depends on the sequence. The fixed byte cost is independent of stream length.

Incompatible values $v_i$ attached to the same unit key give $Sk=\sum_i\beta_i v_i/(\lambda+\sum_i\beta_i)$ when other writes are orthogonal. Thus consistent repetitions overcome shrinkage, while symmetric opposite targets cancel. Greater numbers of independently addressed facts can exceed the address rank. The tests compare against a separate dense batch solve, check positive covariance eigenvalues and exercise nearly collinear float32 streams. These provide evidence at the tested lengths and precisions. Ridge and recursive least squares are established methods. [Hoerl and Kennard, 1970](https://doi.org/10.1080/00401706.1970.10488634) · [Stanford EE263 lecture on recursive least squares](https://web.stanford.edu/class/archive/ee/ee263/ee263.1082/lectures/ls-app2.pdf) · [Batch agreement tests](test_memory21.py)

## Native read correction

Let $r=Su$, $d=r+B(r)$ for the inherited shared bridge, and $z_0$ be the full inherited pre-RMS query output. The original read leaves $h$ intact when $r=0$ and displaces $h$ by at most $2\|h\|$. The corrected read introduces two trained scalars $a,b$ and a shared bias-free rank-16 map $L$. With $n(x)=x/\max(\|x\|,10^{-8})$ and $t=\|r\|/\sqrt H$, compute

$$
w=\tanh(a)n(d)-\tanh(b)n(h)+L(r/\sqrt H),\qquad
z=z_0+2\|h\|\,\frac{t}{0.25+t}\frac{w}{\max(1,\|w\|)}.
$$

The first term can strengthen the retrieved lexical direction. The second can attenuate the query background that contributes competing native logits. The shared map can rotate the retrieved feature. The training loss supplies full-vocabulary rival information. Deployment uses only $r,h$ and shared parameters. The two scalars and the map's output projection start at zero, leaving the initial read identical to $z_0$. For every bank, $\|z-z_0\|\le2\|h\|$ and $\|z-h\|\le4\|h\|$. At zero read, $z=h$. These are bounds on a pre-normalization intervention. They establish neither a positive target logit margin nor preserved behavior under a nonempty irrelevant bank. [Read implementation](memory21.py) · [Zero-state and gradient checks](test_memory21.py)

## Warm starts and state accounting

Each registered cell copies the original additive-gated v2.0 initialization or the selected v2.0 checkpoint for the same seed. The 64-dimensional original retains all parameters and the original order of floating-point operations. The 62-dimensional copies keep columns 0 through 61 of the frozen base-key matrix and rows 0 through 61 of the trained key/query output maps, before normalizing the new addresses. Every other inherited coefficient is copied exactly. This is deterministic truncation. It changes some key overlaps. Paired 62-dimensional additive controls measure this effect separately from changing the write rule. The original source owns independent parameter storage. New checkpoints refuse to overwrite an existing file.

| Writer | Persistent fp32 arrays | Actual bytes per stream | Unused allowance |
|---|---|---:|---:|
| Additive 64 | $2048\times64$ | 524,288 | 0 |
| Additive 62 / selective 62 | $2048\times62$ | 507,904 | 16,384 |
| Ridge 62 | $2048\times62$ and $62\times62$ | 523,280 | 1,008 |

The ridge arrays occupy one contiguous tensor with $S$ in the first 2,048 rows and $P$ in the last 62. Every row is carried and charged. The 62-dimensional additive and selective arms leave their spare allocation unused. The cap compares the bytes of persistent numerical payload. Generic tensor-object headers, process memory, frozen weights, temporary activations and training caches have different accounting scopes. Python tensor metadata includes dimensions that are constant for every stream. The single-stream wrapper stores no content-bearing metadata, index, token history, key list, counter or decoder cache. [Deployment wrapper and serialization](memory21.py)

## Checkpoint and equation replay

Both selected v2.0 checkpoints and both corresponding fresh initializations reproduced their original fp32 states and read residuals exactly on two synthetic lanes of 36 overlapping writes each. Adding the zero-initialized read correction produced the same read residual at every comparison. The maximum absolute difference in the explicit additive coefficient reconstruction was $8.45\times10^{-7}$ or smaller. The maximum difference in the overlap-weighted read identity was $7.23\times10^{-7}$ or smaller.

The recursive fp32 implementation was compared with 1,808 direct float64 normal-equation solves. Every write was checked. The full 2,048-dimensional value test used 16 steps, an overcomplete 31-dimensional value test used 256 steps, and an eight-dimensional near-collinear value test used 1,536 steps. All used 62-dimensional keys. The largest absolute entrywise errors in $S$ and $P$ were $8.25\times10^{-5}$ and $3.11\times10^{-5}$ or smaller. The minimum eigenvalue observed in $P$ was 0.00139922. Its skew was zero at every measured step. This replay executes adapter algebra on synthetic features. It examines neither Qwen logits nor the contents of a sealed panel. [Pinned script](audit_math21.py) · [Numerical receipt and hashes](fixtures.json)

From this directory, use CPython 3.12.10 and CPU PyTorch 2.15.0 with the two original local adapter files. The script sets deterministic CPU execution and one PyTorch thread. It validates each adapter digest against the v2.0 freeze record and uses a fresh receipt path.

```sh
python -B audit_math21.py --checkpoint-201 "$ADAPTER_201" --checkpoint-202 "$ADAPTER_202" --out replay-fixtures.json
```
