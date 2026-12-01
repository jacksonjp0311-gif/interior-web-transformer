# Interior Web Transformer

This repository contains a parallel PyTorch toy and a review of a separate experiment that added persistent packet memory to a frozen local Qwen decoder. The toy and the local graft use different computation graphs. The paper describes both and identifies which one produced each result. [White paper](WHITEPAPER.md)

On a fresh panel of 100 synthetic streams, the **frozen external packet decoder recovered 69 cues with the correct bank and 1 with the swapped bank**. Qwen's native head, restricted to the same 32 cue IDs, recovered **5 with either bank**. The paired advantage of the external readout over the correct-bank native head was 64 percentage points (95% interval 54–74). The external readout met its secondary criteria. The primary native comparison showed zero observed accuracy gain. [Matched results, controls and replay](evidence/matched/RESULTS.md)

| Archived local Qwen test | Result |
|---|---|
| External linear classifier on frozen banks | 558/768 cues recovered (72.66%, context-clustered 95% interval 67.84–76.82%). Chance was 3.125%. The test reused 32 cue identities and held out distractors. |
| Qwen's full-vocabulary head on the same 100 cues across four conditions | Correct bank 1/100, swapped bank 1/100, untouched Qwen 1/100, six-block mean 0/100. All arms used the same context reset. |
| Effect of bank identity after prior-write gradient training | Swapped minus correct cue NLL was +0.0231 nats per cue, with a paired 95% interval of −0.0044 to +0.0585. A cue-specific benefit remains unresolved. |

Under bounded deposits, the packet recurrence bounds the state norm. Holding later deposits fixed at decay 0.9, ten more updates leave **34.87% of an isolated write's amplitude** and **12.16% of its squared norm**. The proof and a two-write example that erases the signal are in the paper. [Derivation and limitations](WHITEPAPER.md#2-what-the-recurrence-proves)

## Verify the published numbers

Run these commands from the repository root. The first two use the Python standard library. The third also needs NumPy. They operate on arithmetic and archived scores, without loading a model.

```sh
python simulate_decay.py
python evidence/verify.py
python evidence/verify.py --intervals
```

The evidence includes synthetic trial rows for both native fits, held-out classifier predictions, configuration and artifact digests. The local Qwen checkpoint, graft and fitted classifier are outside this review package. The public toy uses unmasked attention, a batch-shared bank and a detached state commit. Its training loop serves as a design illustration. [Evidence and replay scope](evidence/README.md) · [Toy](interior_web.py) · [Toy trainer](train.py)

The matched comparison used one frozen inference pass. To replay its statistics from saved predictions, run `python evidence/matched/summarize.py` with NumPy installed. The study is at the human review checkpoint. [Study review](STUDY_REVIEW.md) · [License](LICENSE)
