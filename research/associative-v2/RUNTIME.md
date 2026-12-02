# Frozen Qwen runtime and context reset

The associative interface receives only the present chunk. Each chunk starts at position zero. The runtime passes its ordinary, unpadded native token IDs through the pinned GGUF embedding and all 40 Qwen layers, with the original rotary positions, attention, convolution, Gated DeltaNet, expert routing and weights. The returned `ChunkFeatures` contains the incoming IDs, input embeddings and the last block’s residual at each position. Its `last` property is the final position **before** the model’s output RMS normalization. The worker can batch unrelated streams of identical token length. Each lane has separate activations. The runtime retains no lexical features across feature calls. [Implementation](runtime20.py) · [Runtime fixtures](test_runtime20.py)

For this synthetic grammar the current STORE/READ identifier is the second token and the STORE value is the final ordinary token. Let $E_t$ be the input embedding and $H_{1,t}$ the residual after the first frozen native decoder block. The shared per-token feature is

$$
A_t=E_t+0.125\,\frac{\mathrm{RMS}(E_t)}{\max(\mathrm{RMS}(H_{1,t}),10^{-8})}\,H_{1,t}.
$$

The writer uses $A_1$ and $A_{T-1}$ (zero-based positions) from the factual chunk. It evaluates the **entire current chunk through the first causal block only**. The query reuses $A_1$ from its full native forward. The key depends only on its prefix. The final-value feature can depend on earlier words even when the value token itself stays the same. The field `embedding` continues to contain literal token embeddings. The separate `anchored` field contains these contextual features, and `runtime.lexical(chunks)` is the one-block STORE shortcut. The measured `current_store_first_block` path counts actual current-chunk token positions and includes the cost of native embedding, first-block computation and extraction. [Shortcut parity and prefix-context tests](test_runtime20.py)

The fixed offsets are used only on the current emitted chunk. The associative system keeps its numerical matrix across resets. A private preparation cache can avoid running an identical *current* training or evaluation chunk twice. Such a cache contains benchmarking intermediates and is unnecessary for deployed operation. Vocabulary candidates, reference activations, old text and previously returned feature objects are unavailable to a deployed READ. The comparators below are separate programs of measurement.

## Native output

The native path computes the bridge addition in the last block’s residual coordinates and then applies the original output RMS multiplier, epsilon, and vocabulary matrix. No softmax shortlist is applied. PyTorch differentiates the normalization and affine map with respect to the injected residual during training. The native matrix and frozen decoder are constant. For repeated head evaluations the runtime unpacks Qwen’s actual quantized native head into fp32 once. The frozen loader checks the model, library, splice weights and source-code hashes. The receipt records those hashes and the exact cache size. This reusable weight cache has fixed contents across streams. The held model, private training features and numerical temporaries count toward process memory. [Pinned loader and asset verification](../observability-v1-8/campaign.py)

## Registered reset check

Use a newly loaded model and one common query. The reference calls the original decoder entry point with `use_cache=False` and scores the whole vocabulary. Then run each of two distinct ordinary histories before passing the same query alone through the associative path with its memory disabled. Compare both query outputs with the reference and with one another. The measured maximum absolute full-vocabulary logit difference must be at most 0.001, and the unrestricted winner must agree in each comparison.

The check also observes the operations executed on each of the three query forwards. Every native self-attention operation must see causal queries, keys and values confined to the present query length. Every DeltaNet depthwise convolution must see a present-length input with causal zero padding equal to kernel width minus one. Each recurrent DeltaNet layer must allocate a fresh all-zero initial state with the same shape as the independent reference. Attention and convolution outputs are compared against the corresponding full reference tensors within 0.001. The expected counts are obtained from the loaded layer types. Failure of state, output or wiring parity blocks the downstream study. These checks cover this local implementation and these reset cases. [Reset apparatus and leakage tests](test_runtime20.py)

## Matched historical and replay paths

The historical comparator runs the frozen original adapter with its native bank shape and scalar type, as recorded by the resource receipt. It writes the actual recipient and donor streams separately, sharing only bit-identical streams, with one ordinary-context reset per chunk. For each query it measures three real grafted forwards with the correct final bank, donor final bank, and a literal zero bank. It restores the caller’s original adapter state and detaches the comparator’s bank afterward. The five splices receive the original token sequence; the final-position vocabulary projection is sufficient for next-token scoring.

Full-history Qwen receives the concatenation of all historical chunks and the query as ordinary native context. Equal-byte replay uses a chronological ring of unsigned 32-bit native token IDs with an eight-byte length/cursor header. A budget of $B$ bytes admits $\lfloor(B-8)/4\rfloor$ historical token IDs. Only the newest history tokens fit in the ring. The incoming query consumes no persistent bytes. When the two ordinary input sequences coincide, the run can share their exact native computation. Equal-byte replay supplies an external historical-text comparator. It is excluded from the deployed associative path.

## Timing and reconstruction scope

`Runtime.resources()` records the numbers of calls, lanes, actual token positions and elapsed CPU-workload wall time by path, along with frozen head bytes, one-time head unpack time, historical per-stream state bytes and the frozen parameter check. The `native_head` entry counts actual vocabulary-vector evaluations; sequence-encoder and historical calls are counted separately. A historical store call executes its native terminal as part of the frozen adapter. The independent full-decoder reset reference counts all query positions. The guard records process-tree CPU time and peak resident memory. Caller timings for a matrix write or bridge evaluation after feature preparation exclude the cost of constructing those features. Report a measured timing with the corresponding cache, batch, and path conditions.

## Single-stream deployment and uncached timing

Load the frozen native runtime, then load a selected checkpoint with `Memory.load(path)`. Each `StreamMemory` instance owns a single numerical matrix, initialized to zero. `store(token_chunk)` updates that matrix from ordinary present-chunk tokens. `recall(query_tokens)` recomputes current Qwen query features from scratch and returns the full native vocabulary logits. READ leaves the matrix unchanged. `reset()` clears it. Instances can share the same frozen runtime and trained memory parameters. The wrapper holds no feature cache or historical token prefix. [Deployment wrapper](deploy20.py) · [Public entry-point tests](test_deploy20.py)

```python
from deploy20 import StreamMemory
from memory20 import Memory

stream = StreamMemory(runtime, Memory.load(checkpoint))
stream.store(fact_token_ids)
logits = stream.recall(query_token_ids)
winner = int(logits.argmax())
stream.reset()
```

The optional live timing uses one fixed group per sealed panel after primary scoring. Assignment zero supplies one single-fact query for key zero and one crossed query for the earlier of the two stored keys. Each of four methods receives the same facts and query. There is one uncached, strictly serial, one-lane run per case and method with zero additional warm-up trials. The model and native head are already resident. Method order reverses on the second task. The historical arm performs a correct-bank query only. Intact history and equal-byte uint32 replay are timed separately even when they contain the same tokens. The replay buffer includes an eight-byte cursor/length header. The intact full-history figure counts only the retained native token payload. Per-row wall times include STORE processing, current READ processing and the full native head, with accuracy scored afterward. A soft-timeout receipt preserves completed measurements. These few individual timings do not estimate population latency or speedup.
