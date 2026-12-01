# Study review checkpoint

## Earlier archive audit

The workstation process and queue check found no active or queued study. The related chat finished after forwarding the request. This cycle used existing source, run logs and synthetic predictions. It started zero training or evaluation runs and scheduled zero further runs. The original checkout and experiment artifacts were retained locally. The public evidence release contains numerical trial rows and a score verifier.

The paper corrects the decay units and the scope of the bounded-state argument, documents the public toy and local sequential graft, and replaces the earlier compute estimate with a projection count and a requirement for measurements. The README gives the same empirical results as the paper. [White paper](WHITEPAPER.md) · [Score provenance and replay](evidence/README.md)

### Additional archived observations

- In an initial local smoke test, the web and mean each saw 24 training tokens and 16 evaluation tokens. Both missed both delayed cue targets. Their evaluation next-token NLLs were 9.260 and 12.212, respectively. The web's training packet-bank norm increased from 0.357 to 0.521 across three chunks. Block divergence was logged as the mean pairwise Euclidean distance between the six block summaries. Neither diagnostic measures cue identity. These descriptive values come from the original local smoke logs and are outside the public per-trial replay.
- Before grafting, the local GGUF reader and llama.cpp CPU engine agreed on the top token for five fixed prompts. Their top-32 lists shared 28–31 entries. That limited check leaves numerical parity elsewhere untested.
- The two 24-update fits each saw 384 next-token targets including 64 delayed recalls. In the prior-write gradient fit, correct-bank cue NLL fell by 0.08394 nats relative to the detached fit (paired 95% interval 0.04884 to 0.12417). Swapped-bank cue NLL also fell, by 0.05353 (0.02462 to 0.08477). Correct banks won on 25 of 50 pair averages in the second fit. Untouched and mean controls reproduced their predictions across fits. The paired contrast and its uncertainty are reported alongside exact recall. [Native results](WHITEPAPER.md#3-native-qwen-recall)
- Held-out classifier recovery varied from 11 to 29 correct among the 32 cues for an individual distractor triple. The clustered interval describes variation across those contexts conditional on a fitted encoder and readout. The study supplies no estimate across independent model fits. [Classifier results](WHITEPAPER.md#4-decoding-the-frozen-bank)

## Approved matched-panel cycle

After human approval, the following protocol was executed once. The input manifest, outcome definitions and scoring code were committed locally before any fresh predictions were opened. [Frozen specification](evidence/matched/PROTOCOL.md)

| Decision made before collecting data | Approved specification |
|---|---|
| Primary outcome | Difference in 32-way top-1 cue accuracy between the frozen native head with its own bank and with its twin's bank. Report correct minus swapped with a 95% percentile interval resampling whole pairs. Keep all ties deterministic by lowest token ID. |
| Fresh holdout | Commit the input manifest's SHA-256 digest before opening predictions. Generate 50 fresh pairs (100 streams) from a new fixed seed, 20261213. Use the same 32 cue classes with total counts differing by at most one. Within a pair, use two different cues, the same three history distractors and the same fourth query distractor. Use odd distractor IDs in 33–63, unique history triples across pairs, and exclude triples from all earlier training and evaluation manifests. Verify no stream overlap before opening predictions. |
| Fair controls | Freeze the same Qwen, fitted web and ridge classifier. Reset all state per stream. Use identical history, query, candidate cue IDs and tie rule in every applicable arm. Score native correct, swapped, untouched and six-block mean on every stream. Record the external classifier on the saved own and swapped history banks before the query. Its readout observes a different tensor. Report secondary scores and full-vocabulary native hits separately. |
| Resource limits | One manual, local CPU job, up to 8 compute threads, 30 minutes elapsed, 48 GiB process working set and 1 GiB new output. One panel, one scoring pass per condition, no fitting or tuning. Abort on a limit and report the reason and all completed pairs as descriptive, without a confirmatory verdict. |
| Stop and review | Check for an active or queued study immediately before launch. If one exists, wait and inspect its results. Record input and artifact hashes, all arms and any deviations. Stop after this panel for human review, including if the result is null, incomplete or inconclusive. |

The 50-pair evaluation completed within the limits. Native own-minus-swapped 32-way accuracy differed by 0 percentage points. The external reader recovered 69/100 cues with its own bank versus 1/100 with the donor bank and met all three secondary criteria. All controls, including the full-vocabulary native null, are recorded. A further cycle requires a new human decision. [Full results](evidence/matched/RESULTS.md)
