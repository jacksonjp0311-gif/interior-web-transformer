# Frozen cue readouts on one matched holdout

This is the human-approved evaluation from the [study review](../../STUDY_REVIEW.md). It tests whether a frozen native head uses the identity of the packet bank and whether the already-fitted external cue readout transfers to the same streams. It uses an explicit recall position. Both the cue set and that position are known to the task wrapper. No target label is available to either reader when making a prediction.

## Inputs frozen before scoring

Use the single preregistered seed 20261213 and 50 pairs of distinct cues, with cue IDs 0–31 occurring three or four times each across the 100 streams. Twins share their four distractors. Use odd distractor IDs 33–63, with 50 distinct history triples that exclude previous web training, smoke streams, native evaluation, and both probe splits. Commit the 100 rows, their SHA-256 digest, this specification and scoring code before reading any new predictions. A fresh manifest tests transfer to different distractor sequences while reusing the same 32 cue identities and distractor vocabulary.

## Frozen conditions

Each stream starts with fresh native context and near-zero packet state. Present the cue followed by three distractors, then capture the committed bank. The external classifier computes the frozen affine readout on this bank before the fourth distractor enters the model. An explicit recall request returns the cue ID with the largest of its 32 scores. The native query is the fourth distractor in a fresh chunk. Use the original frozen Qwen checkpoint, the frozen prior-write-gradient adapter and the archived ridge decoder. The query is identical within each donor pair.

Score native correct bank, native swapped bank, untouched Qwen and six-block mean pooling on both the 32 cue IDs and the full vocabulary. Score the external readout on its own and its twin's bank over the same 32 candidates. Lowest token ID breaks a tie. Verify reciprocal donors, matching query tokens, donor prediction equivalence and frozen controls. The external readout is a wrapper outcome. The four native conditions use Qwen's vocabulary head. This panel does not apply the proposed hidden-vector adjustment.

## Outcomes and reporting

- **Primary.** Native 32-way top-1 accuracy with correct minus swapped packets. Evidence for a positive native effect requires the lower endpoint of its predeclared paired 95% interval to exceed zero.
- **Secondary.** Report external own-bank accuracy, external own minus swapped accuracy, and external own minus native own accuracy. To call the external readout successful on this panel, require the lower endpoints to exceed uniform chance (1/32), zero and zero, respectively. The latter two are paired differences. These are prespecified descriptive secondary comparisons. The swapped external condition has deliberately different donor cues, so its expected score need not equal uniform guessing.
- Use percentile intervals from 100,000 resamples of the 50 complete pairs, seed 1705. Resample the same pair indices for all comparisons. Record the full predictions and counts for every arm, including all four native full-vocabulary hit counts. Retain negative results. A positive external result does not substitute for the primary endpoint. Publication of a supported finding includes the entire panel and its limitations.

## Resource limits and stop

One local CPU evaluation, up to eight compute threads, a 30-minute wall-clock ceiling, 48 GiB process working set and 1 GiB of new output. Freeze all parameters and perform no tuning, optimization or model updates. Score each condition once, reusing identical donor predictions where appropriate. If a limit is reached, stop and report all completed pairs descriptively. A further panel requires a human decision.
