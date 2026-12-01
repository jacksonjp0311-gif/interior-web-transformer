# Phase A results — cue identity after the first read projection

On 64 previously measured single-fact streams, a fixed inverse of the frozen first read-output projection recovered the same 32-way winner as the pre-projection reader on every lane, including its mistakes. Of 32 targets per domain, this reader recovered 25 familiar and 31 historically unseen cues. The ordinarily calibrated reader applied directly to projected vectors recovered six in each domain. Both readers operate externally. With the ordinary bank path through Qwen's native head, all three bank conditions recovered one cue per domain among 32 candidates and zero across the unrestricted vocabulary. [Raw predictions](development/geometry_predictions.jsonl) · [Phase A methods](PHASE_A_MATH.md)

## Fresh reproduction on historical inputs

The fresh worker used historical replication A with the original six reference contexts, 192 enrollment histories, 16 twin contexts per domain and the same labels for every candidate. The external verifier matched all ten enrolled stage-specific reader receipts to v1.5, covering centers, templates, calibration cosines and score scales. The 64 lane-level conventional winner checks passed across all tested arms. The largest absolute conventional stage-score difference was $8.44\times10^{-15}$, with zero difference in all saved native/intact candidate logits and all compared decomposition scalars. The numerical reproduction satisfied its declared tolerances. Historical B enters only through the archived recount. Phase A took 267.58 seconds against its 400-second allocation. [Fresh numerical receipt](development/phase_a.json) · [Historical archive](../read_v1_5/archive_sha256.json)

| Measured arm, immediate query | Familiar two-choice | Familiar 32-way | Historically unseen two-choice | Historically unseen 32-way |
|---|---:|---:|---:|---:|
| First deposit, correct bank | 30/32 | 24/32 | 32/32 | 32/32 |
| Committed bank, correct | 32/32 | 28/32 | 32/32 | 31/32 |
| Ordinary mixture, correct | 32/32 | 25/32 | 32/32 | 31/32 |
| Ordinary projection, correct | 17/32 | 6/32 | 21/32 | 6/32 |
| Inverse projection, correct | 32/32 | 25/32 | 32/32 | 31/32 |
| Inverse projection, swapped | 0/32 | 0/32 | 0/32 | 0/32 |
| Inverse projection, zero | 16/32 | 1/32 | 16/32 | 1/32 |

Two-choice scores give half credit for ties. The paired inverse-minus-ordinary projected **32-way** gains were 59.375 [40.625, 78.125] percentage points familiar and 78.125 [62.5, 90.625] points historically unseen. The two-choice gains were 46.875 [31.25, 62.5] and 34.375 [21.875, 43.75] points. The inverse recovered positive symmetric margins of 2.567 [2.251, 2.895] and 4.005 [3.612, 4.406] in mixture-reader calibration units. Against zero, the inverse gained 75 [56.25, 90.625] and 93.75 [84.375, 100] percentage points in 32-way recall. Intervals are 20,000-draw pointwise percentile intervals over paired twin contexts within A, conditional on these references and alphabets.

Each +1 cyclic permutation of the inverse-reader labels scored 0/32 in 32-way recall. None of the 256 shared random column permutations matched the inverse's actual 32-way, two-choice or margin outcome in either domain. Mean null 32-way accuracy was 3.15% familiar and 3.20% historically unseen. These are controls on class assignment within an externally enrolled alphabet. [All control scores and uncertainty](development/phase_a.json)

## Geometry of the frozen map

| Measurement | Familiar | Historically unseen |
|---|---:|---:|
| Dimension of independently enrolled mixture cue span | 31 | 31 |
| Minimum and maximum singular values on that span | 0.515, 3.911 | 0.521, 2.902 |
| Restricted condition number | 7.60 | 5.57 |
| Mean squared overlap of cue span with retained inverse directions | 0.9932 | 0.9938 |
| Reference between-/within-class scatter ratio, mixture → projected | 3.698 → 2.330 | 4.726 → 2.269 |
| Mean held-out relative inverse reconstruction error | 7.45% | 7.59% |
| Maximum held-out relative inverse reconstruction error | 11.33% | 12.34% |

The full $2048\times2048$ map had numerical rank 2,048 at the prescribed relative threshold $10^{-8}$. Its singular values ranged from $8.0675\times10^{-5}$ to 5.50481, with 2-norm condition number 68,235 and energy effective rank 1,091.65. The inverse retained 2,035 singular directions at the stricter $10^{-3}$ cutoff. Only 3.33% of familiar reference cue-span energy and 2.46% of historically unseen cue-span energy lay in the top 32 input singular directions, weighting each orthonormal cue-span dimension equally. Corresponding output-span overlaps with the top 32 left singular directions were 9.43% and 8.90%. The observed and linearly predicted reference output class means agreed to relative Frobenius errors of $2.03\times10^{-5}$ and $1.63\times10^{-5}$. These spectra, overlaps and scatter estimates describe this model and these two context-centered prototype examples per class. The empirical cue-span condition numbers constrain only the measured reference directions.

The frozen projection changes the relative weighting of directions, and between-class separation relative to within-class variation drops in the projected coordinates used by the ordinary cosine reader. Re-expressing projected observations in mixture coordinates recovers every original top-1 ID despite the reconstruction error. This establishes cue accessibility after projection under the enrolled inverse reader on historical A. Exact arithmetic invertibility, the remainder of each ranked list, and the model's ability to use the inverse coordinates in its ordinary output pathway are outside this finding. [Spectra and reference Gram matrices](development/phase_a.json)

## Content and routing in the twin contrast

For each own-minus-donor pair, the content term changes the bank while holding attention at the twin midpoint. The routing term changes attention while holding bank values at their midpoint. The table gives mean Euclidean norms across 16 twin contexts per domain. Alignment is the sum of the content–routing dot products divided by the sum of the products of their norms. Brackets give pointwise 95% whole-context bootstrap intervals (20,000 draws, seed 160501).

| Domain and space | Content norm | Routing norm | Total difference norm | Alignment [95% CI] |
|---|---:|---:|---:|---:|
| Familiar mixture | 0.000770 | 0.000079 | 0.000786 | 0.138 [0.117, 0.156] |
| Familiar projected | 0.000584 | 0.000366 | 0.000860 | 0.652 [0.535, 0.729] |
| Historically unseen mixture | 0.001218 | 0.000087 | 0.001237 | 0.175 [0.146, 0.208] |
| Historically unseen projected | 0.000853 | 0.000373 | 0.001124 | 0.652 [0.486, 0.742] |

The projection reduced the content norm and amplified the routing norm in both domains. Their cross-dot was positive in all 32 distinct pairs before projection and in 30 afterward. The measured loss in cue discrimination therefore coincided with positive average geometric alignment. Against a zero incoming bank the mean projected difference norm was much larger, 0.12894 familiar and 0.12842 historically unseen, because that comparison includes the response to carrying an entire history. Across both controls and domains, maximum absolute coordinate errors in reconstructing the mixture, projected vector and post-addition residual were $2.48\times10^{-10}$, $3.04\times10^{-9}$ and $4.48\times10^{-7}$, respectively. [Paired scalar measurements](development/geometry_predictions.jsonl) · [Decomposition identity](../read_v1_5/MATH.md)

## Ordinary language-model output

| Native path | Familiar 32-way | Familiar unrestricted | Historically unseen 32-way | Historically unseen unrestricted |
|---|---:|---:|---:|---:|
| Correct bank after context reset | 1/32 | 0/32 | 1/32 | 0/32 |
| Swapped bank after context reset | 1/32 | 0/32 | 1/32 | 0/32 |
| Zero bank after context reset | 1/32 | 0/32 | 1/32 | 0/32 |
| Untouched Qwen, intact history | 28/32 | 26/32 | 29/32 | 3/32 |

The intact history shows how candidate restriction can mask an output-production limitation, especially on the historical unseen panel. The projected-bank inverse never changes the model's residual stream. The ordinary suffix's poor native recall remains unresolved by Phase A. The sealed v1.6 two-fact study supplies a separate native test with different inputs, endpoints and replication. The eight v1.5 archive digests, 138 paired statistic groups, complete fresh candidate arrays and the spectral Gram identities can be checked without the local model. The public scalar and Gram receipts cannot rederive the private map or its singular vectors from first principles. [Independent verifier](verify_geometry16.py) · [Independent receipt](phase_a_verification16.json)
