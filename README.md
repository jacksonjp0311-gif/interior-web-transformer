# Interior Web Transformer

This repository contains a parallel PyTorch toy and a review of a separate experiment that added persistent packet memory to a frozen local Qwen decoder. The toy and the local graft use different computation graphs. The paper describes both and identifies which one produced each result. [White paper](WHITEPAPER.md)

**Research package v1.5.0.** The first replicated decline came when the read-output projection mapped the attention mixture into the query residual. Enrolled 32-way recall fell from 49/64 to 10/64 familiar and from 59/64 to 16/64 unseen across this boundary. No magnitude-matched intervention qualified as an external or native rescue. Two cue-free chunks also reduced bank recall when packet writes continued. [Read-channel results and figure](evidence/read_v1_5/RESULTS.md) · [Counterfactual geometry](evidence/read_v1_5/GEOMETRY.md) · [Raw data and replay](evidence/read_v1_5/REPLAY.md)

**Research package v1.4.0.** The accumulated packet bank retained readable cue identity at every write. Its enrolled slot-sum reader scored **56/64 familiar and 64/64 unseen** at commit. The first replicated decline was from the final bank to the first query injection. Native Qwen scored **2/64 restricted and 0/64 unrestricted** in each domain under correct, swapped and zero banks. No site met the preregistered Jacobian fidelity criteria in both replications. [Results and figure](evidence/transport_v1_4/RESULTS.md) · [Counterfactual validation](evidence/transport_v1_4/FIDELITY.md) · [Replay](evidence/transport_v1_4/REPLAY.md)

**Research package v1.3.0.** Two independently calibrated readers looked at the same first-writer deposit. The flattened view recovered **3/64 familiar and 9/64 unseen identities** among 32 candidates. Summing the rows and reading their unit direction yielded **46/64 and 61/64**, versus zero hits after swapping in each domain. All candidates had labeled reference examples. First-writer measurement sensitivity passed in both replications. What survives later mixed writes and drives native recall remains unresolved. [First-writer results](evidence/first_writer_v1_3/RESULTS.md) · [All stages](evidence/first_writer_v1_3/STAGES.md) · [Numerical replay](evidence/first_writer_v1_3/REPLAY.md)

**Research package v1.2.0.** On matched keyed streams, both replications showed the first measurable decline in cue discrimination between the first writer input and the sparse deposit. The original-grammar positive control scored **41/64** with the correct bank and **0/64** swapped. On unseen keyed cues the final readout without enrollment scored **1/64** correct and **2/64** swapped. Native packet recall yielded zero unrestricted hits across both keyed domains. On the English panel the web increased mean token NLL against both baselines. All independent suites completed and four dependent claims remained blocked. [Results](evidence/qualification_v1_2/RESULTS.md) · [All gate decisions](evidence/qualification_v1_2/GATES.md) · [Offline replay](evidence/qualification_v1_2/REPLAY.md)

**Research package v1.1.0.** The first unresolved measurement of cue identity was immediately after storage. With matched single-fact histories, the enrolled reader achieved **62.50% and 53.12%** balanced two-choice accuracy on familiar cues in replications A and B and **65.62% and 56.25%** on unseen cues. Neither domain qualified for strong replicated discrimination. Native Qwen with the correct bank scored **50%** in all four cells. With intact ordinary context it chose the correct member of every twin, recovering **53/64** familiar and **24/64** unseen cues over its full vocabulary. The answer-exposed ceiling was **64/64** and **62/64**. [Component diagnosis](evidence/diagnostic_v1_1/RESULTS.md) · [Raw twin measurements](evidence/diagnostic_v1_1/pairs.jsonl) · [Replay](evidence/diagnostic_v1_1/REPLAY.md)

**Research package v1.0.0.** A preregistered test of 64 previously untested cue IDs failed to qualify transferable packet recall. On 100 paired streams, a reader with no labeled examples of those identities scored **4/100** among 32 choices with the correct bank, **2/100** with the donor bank and **4/100** with a zero bank. Native packet recall scored **4/100** under each intervention and **0/100** over the full vocabulary. Ordinary Qwen with the intact history scored **71/100** restricted and **29/100** unrestricted. Demonstrating the answer twice in ordinary context yielded **99/100** and **96/100**. [Unseen-cue results](evidence/unseen_v1/RESULTS.md) · [Raw predictions](evidence/unseen_v1/predictions.jsonl)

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

Each of the seven follow-up evaluations used one frozen inference run. Replay the latest statistics with `python -B evidence/read_v1_5/analyze.py`. Independently recount the scores and routing with `python -B evidence/read_v1_5/verify_archive.py` and `python -B evidence/read_v1_5/geometry_checks.py`. The program is at human review. [Read-channel results](evidence/read_v1_5/RESULTS.md) · [Study review](STUDY_REVIEW.md) · [License](LICENSE)
