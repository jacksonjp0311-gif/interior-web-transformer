# Matched-panel cue recall

**The frozen native Qwen head recovered 5 of 100 cues with the correct packet bank and 5 of 100 with its twin's bank when restricted to the 32 possible cues.** The prespecified test found no native accuracy gain from supplying the correct bank. On the same streams, the frozen external decoder recovered 69 of 100 cues with the correct bank and 1 of 100 after swapping. [Protocol](PROTOCOL.md) · [Score summary](summary.json)

## Top-1 recall on the same 100 streams

| Readout | Bank or control | Hits among 32 cues | Hits over full vocabulary |
| --- | --- | ---: | ---: |
| Native Qwen head | Correct bank | 5 | 2 |
| Native Qwen head | Swapped bank | 5 | 2 |
| Native Qwen head | Untouched Qwen | 3 | 2 |
| Native Qwen head | Six-block mean pooling | 3 | 0 |
| External affine decoder | Correct bank | 69 | — |
| External affine decoder | Swapped bank | 1 | — |

The native head ranked the vocabulary after the query. Its restricted score uses those same logits for cue IDs 0–31. The external decoder has 32 outputs and reads the committed bank directly. The task wrapper knows the cue alphabet and when to request recall. A uniform guess among the 32 cues has 3.125% accuracy. The swapped bank comes from a twin with a deliberately different cue, so its accuracy can differ from that chance rate. [Inputs](inputs.jsonl) · [Per-stream predictions](predictions.jsonl)

## Paired comparisons

**Primary outcome.** Correct minus swapped native 32-way accuracy was **0 percentage points**, with a paired empirical 95% interval of **[0, 0]**. Every observed twin pair had the same *number* of correct predictions under both bank assignments. Resampling whole pairs therefore always gave a difference of zero. This panel supplies no evidence of a positive effect, and the degenerate interval cannot establish equivalence on new streams.

**Prespecified secondary outcomes.** The frozen external readout met all three criteria for this panel. Its correct-bank accuracy exceeded uniform chance, and both paired advantages had positive lower endpoints.

| Secondary 32-way outcome | Estimate | Paired 95% interval |
| --- | ---: | ---: |
| External correct-bank accuracy | 69% | 60% to 78% |
| External correct minus external swapped | +68 percentage points | +58 to +77 percentage points |
| External correct minus native correct | +64 percentage points | +54 to +74 percentage points |

All intervals use 100,000 percentile bootstrap resamples of the same 50 whole twin pairs (seed 1705). They reflect variation across the observed pairs with the model, adapter and external decoder held fixed. The secondary findings show that the saved bank carried cue information the external readout could use. They leave the contribution of individual write and read projections, variation across fits and ordinary language generation unmeasured. [Analysis code](summarize.py) · [Score summary](summary.json)

## Scope and reproducibility

Each pair used two distinct cues, the same three history distractors and the same fourth distractor as its query. The 50 history triples were fresh relative to the archived training and evaluation inputs. The external decoder read each bank after the four-token history and before the query. The native decoder received the query in a new chunk with its decoder cache reset. The protocol, inputs and scoring code were frozen before inference. The earlier 558/768 frozen-bank result and 1/100 native result refer to different panels. [Input receipt](inputs-receipt.json) · [Frozen protocol and code](https://github.com/jacksonjp0311-gif/interior-web-transformer/tree/14ce9295730434037ae4a2c42045173007e410fe/evidence/matched) · [Earlier results](../README.md)

The implemented query-time readout is `read_cues_from_banks(banks, weight, bias)` in the frozen runner. Load the fitted coefficients once using `load_ridge(path)`. At an explicit recall request, pass the bank saved after the cue and three distractors, before any query write. The function returns one cue token ID per stream. Qwen's native head and parameters stay frozen.

From the repository root, replay the counts, donor checks and intervals from the published predictions with Python and NumPy.

```sh
python evidence/matched/summarize.py
```

Reproducing inference with the [local runner](run_panel.py) requires the hash-matched local Q4 GGUF checkpoint, ggml library, surgery source, trained adapter, archived ridge decoder and pinned input manifest. The single CPU run completed all 100 streams in **214.562 seconds** using eight compute threads and one PyTorch interop thread. The largest sampled working set was **12,735,864,832 bytes**. The log and predictions occupied 44,357 bytes. The approved caps were 30 minutes, 48 GiB of working set and 1 GiB of new output. This cycle ends at human review. [Resource receipt](resource.json)
