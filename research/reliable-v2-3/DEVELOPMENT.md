# Native controller development

## Frozen design

The experiment starts both seeds from their corresponding v2.2 D checkpoint. Each seed has a matched pair of controllers at widths 4, 8, 16 and 32. Both members use the same trainable parameters, initialization, forward and backward work, optimizer and examples. Only the region-loss multiplier changes. The writer, addresses, value encoder, inherited v2.1 readout, Qwen and vocabulary head are frozen. The retained matrix and inverse covariance occupy 523,280 bytes per stream. Training inputs include labels. Deployed readers receive the current query and the carried numerical state.

Forty independent training groups supply two groups per optimizer update. Each group contributes both reciprocal assignments. Task cells rotate over one or two facts with delays of 0, 2, 8 and 32 chunks. Delayed examples use unrelated or competing writes. Both members of each pair see identical factual, ordinary-language and auxiliary cases. The first 12 development groups form the monitoring set. The remaining 12 are reserved for selection. Only training examples can supply auxiliary constraints. Independent sealed panels A and B stay outside the fit process.

## Objective

The loss uses the following weights. Each component is a mean over the applicable units in its batch.

| Component | Weight | Unit |
|---|---:|---|
| Native next-token cross-entropy | 1 | Full normalized vocabulary |
| Individual margin hinge | 0.8 | Deficit below one native logit unit against the strongest rival |
| Joint margin hinge | 1 | Deficit below one for the weaker answer in each crossed assignment |
| Reciprocal bank contrast | 0.4 | Hinge on the target–foil gap under the recipient versus donor bank |
| Intact-history teacher KL | 0.15 | Native answer distribution |
| Ordinary-language preservation | 0.5 | Native KL plus positive target-NLL increase |
| Retention | 0.2 | Positive decline in the target–foil gap relative to the immediate state |
| Intervention magnitude | 0.01 | Squared displacement divided by squared query norm |
| Region loss | 0 or 0.5 | Worst normalized deficit over verified training cuts plus trust deficit |

Native margins and cross-entropy use the actual frozen RMS-normalized vocabulary head. A recipient and its opposite assignment have identical query tokens. The opposite bank goes through the model on its own lane. Its logits and gradients implement the swap at the recipient target. Single-fact examples have zero joint hinge. AdamW uses learning rate 0.0015, weight decay 0.0001 and global gradient clipping at 1.

Each region stores rival-row cuts and a factor for the RMS denominator. On its independent training representation, the fitter checks the witness through the actual native head at the prescribed target, verifies its physical bounds and requires margin at least 0.999, allowing 0.001 numerical drift from the oracle's original unit-margin certificate. The controller then predicts its own coefficient. The auxiliary loss evaluates that prediction after its physical cap against every archived cut for the example and a signed alignment floor of 0.05. Its prediction can differ from the certified witness and still receive zero loss. The loss excludes the witness coordinate itself. The finite rival subset is an outer approximation, so zero cut loss by itself does not certify the prediction against the full vocabulary. Only a full head evaluation measures native success.

The fixed cyclic auxiliary batch contains at most four eligible training questions per seed and width. The zero-weight comparison performs the same auxiliary passes and contributes zero auxiliary gradient. A region-trained candidate is eligible for selection only with at least one independently rechecked training region at that width under each seed. The counts in the receipt give the coverage of this intervention.

## Stopping and selection

The common update checkpoints are 0, 160, 320, 480 and 640. From 320 onward, stop at the first checkpoint where every arm and seed stayed within 0.04 unrestricted accuracy, 0.04 joint accuracy where applicable and 0.025 native NLL in each of the last two adjacent intervals. The three monitoring conditions are one and two immediate facts and two facts after eight competing chunks. The maximum is 640 updates per arm. The fit has a 14,400-second wall limit, including a 3,600-second oracle ceiling and a 2,400-second reserve for selection. If the reserve begins mid-tier, selection may use the last complete matched tier of at least 320. A shorter tier leaves qualification blocked. Checkpoint files remain private.

Selection uses six prospectively shared cells. They cover immediate one- and two-fact tasks and two-fact tasks after 8 or 32 competing or unrelated chunks. In lexicographic order, prefer an eligible candidate, one passing language preservation on both seeds, and one passing every development performance gate. Among remaining ties prefer highest worst-cell joint accuracy, highest minimum unrestricted accuracy, highest mean unrestricted accuracy and lowest mean native NLL. The last tiebreak is increasing width, then zero-weight before region supervision.

Immediate unrestricted accuracy must reach 80% and delayed accuracy 65%. Correct-minus-swapped and correct-minus-zero grouped lower confidence limits must exceed zero. Crossed joint accuracy must reach 80% with a positive assignment-specific interaction lower limit. Delayed accuracy minus 80% of matched immediate accuracy must have a nonnegative lower limit. For carried and zero banks, the upper limit on ordinary-language mean NLL increase is at most 0.25 nats. Selection uses 10,000 paired context-group resamples with fixed seed 210901. Independent monitoring and selection groups prevent adaptive ranking on the sealed panels. Both the winner and opposite supervision arm at exactly the same width and step are frozen before sealed evaluation. Passing development alone does not qualify a reader.

## Receipts and replay

The training archive records each arm, step, group, assignment, query, actual swapped scores, unrestricted rank and rival, log partition, full margin and component losses. Each auxiliary observation records an effective coefficient for a training case, its weakest cut margin and signed alignment. The archive also records cache parity, frozen hashes, common-tier hashes, validation rows and stopping milestones. Each publication aggregate should state how many groups, queries, updates and conditions were complete.

From the repository root, run the following CPU checks with the environment used by the campaign.

```sh
python -m unittest discover -s research/reliable-v2-3 -p test_fit23.py -v
python research/reliable-v2-3/verify_fit23.py --archive path/to/fit-receipts --panels research/reliable-v2-3/panels --out fit-recount.json
```

The independent verifier uses NumPy and JSON receipts. It repeats target mapping, swap pairing, both native hinges, cross-entropy and region-loss arithmetic. It recounts development from the per-query rows and checks selection and checkpoint pairing. Native logit generation, teacher KL and other forward-time regularizers require the original local runtime to reproduce.
