# Replaying the saved synthetic memory results

The published rows cover two four-arm native recall panels and one decoder test. On these streams, a fitted decoder recovered 558 of 768 cues from the frozen packet bank (72.66%, uniform chance 3.125%). With the cross-chunk writer gradient, Qwen's native head recovered 1 of 100 cues with the correct bank and 1 of 100 with its paired donor's bank. These measurements address different readouts, candidate vocabularies and test panels.

## Run locally

From the repository root, run the first command with Python 3.8 or newer. The second also requires NumPy 1.20 or newer. Both read the archived rows and run entirely on CPU. The replay was checked with Python 3.12.10 and NumPy 2.5.4.

```sh
python evidence/verify.py
python evidence/verify.py --intervals
```

The default replay hashes the files, matches donors and controls, and recalculates top-1 hits, mean negative log likelihood (NLL, nats per cue), paired mean NLL contrasts, decoder accuracy and uniform chance. The optional replay also checks the published interval endpoints and shuffled-label statistics. It holds all predictions fixed. A failed check exits with an error. The hash of the manifest is pinned in the verifier, and the manifest pins the exact archived row bytes. The reviewed Git commit identifies the verifier version.

## Which measurements were saved?

| File | Rows | Observation |
| --- | ---: | --- |
| [recall-detached.jsonl](recall-detached.jsonl) | 100 | Each cue's native prediction and target NLL for correct, swapped, untouched and mean-pooling conditions after training with a detached incoming bank |
| [recall-crossgrad.jsonl](recall-crossgrad.jsonl) | 100 | The same trials after allowing recall loss to reach the preceding chunk's writes |
| [decoder.jsonl](decoder.jsonl) | 768 | Each held-out bank's cue, distractors, predicted class, runner-up and score margin |

All three files are byte-identical copies of the original synthetic measurement rows. The [manifest](manifest.json) contains selected settings, SHA-256 identifiers for original artifacts and reference statistics from the local reports. Runtime settings, fit history, model and readout identities, train-set exclusion checks and stored per-trial scores come from those archives. Recomputing scores directly from the checkpoint, packet banks or fitted ridge coefficients requires additional local artifacts. The portable replay starts at the saved predictions and NLL values.

### Native readout

The two fits used the same initialization and token stream. Each test pair used two distinct cues and shared distractors. Swapping exchanged banks within that pair. The cache reset between chunks. The native head ranked the full vocabulary. The verifier checks cue and donor identities and equality of every saved control prediction, hit flag and NLL across fits.

| Condition | Detached hits | Detached mean NLL | Cross-chunk hits | Cross-chunk mean NLL |
| --- | ---: | ---: | ---: | ---: |
| Correct bank | 1/100 | 7.001972 | 1/100 | 6.918032 |
| Swapped bank | 1/100 | 6.994630 | 1/100 | 6.941099 |
| Untouched Qwen | 1/100 | 8.541090 | 1/100 | 8.541090 |
| Six-block mean pooling | 0/100 | 16.635971 | 0/100 | 16.635971 |

Positive swapped-minus-correct NLL favors the correct bank. For the detached fit the mean was −0.00734 nats (95% interval −0.01991 to +0.00417). For the cross-chunk fit it was +0.02307 (−0.00442 to +0.05845). Its paired change was +0.03041 (−0.00073 to +0.07036). The intervals cover zero. The lower NLL shared by the two packet conditions therefore does not establish cue-specific retrieval. Bootstrap draws resample the 50 whole twin pairs and retain the correspondence between fits.

### Frozen-bank decoder

The local archive records one affine ridge classifier trained on 768 synthetic banks, each captured after a cue and three distractors using the frozen cross-chunk adapter. All 32 cues occurred once in each training context. The test used the same cue alphabet with 24 different distractor triples. Probe training used even distractor token IDs from 32 to 62, while the held-out triples used odd IDs from 33 to 63. The portable replay checks the complete cue balance and distractor identity within every test context.

Uniform guessing among 32 classes would yield 24 correct on average. The observed 558/768 has a 95% bootstrap interval of 67.84% to 76.82% when the 24 whole distractor triples are resampled. Holding predictions fixed, 0 of 20,000 within-triple label shuffles reached 558. The largest simulated total was 45. The one-sided plus-one estimate was 1/20,001. Both the probe and native intervals describe variation across test contexts conditional on the fitted parameters. Variation across training seeds and performance on natural language remain unmeasured.
