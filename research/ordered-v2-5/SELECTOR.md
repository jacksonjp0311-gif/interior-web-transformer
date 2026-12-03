# v2.5 role selection

The target is a short, structured record. The selector learns to recognize relative field cues in a current token sequence. Each key and relation occupies one token after its cue. The value occupies one to four contiguous tokens after the value cue. It can end at the chunk boundary or at a learned field boundary. A query ends with the value cue. The role model sees the complete current chunk, so the local context can include a token to the right. It never sees future generated tokens or a previous chunk.

## Frozen features and fitted parameters

The frozen Qwen input embedding yields $e_i$ for token $i$. For each seed $s$ in 201 and 202, initialize a private CPU PyTorch generator with $251000+s$. Draw a permutation of embedding dimensions and then one random sign per permuted coordinate. Fold the permuted signed coordinates by summing coordinates with the same index modulo 256. Normalize the result to obtain $f_i$. Missing neighbors are zero. The same contextual feature applies at every position.

$$
x_i=\operatorname{normalize}(0.05f_{i-1}+f_i+0.10f_{i+1})
$$

The training data contain both reciprocal fact assignments and both questions in every training variant, absent questions, competitors and ordinary prompt prefixes. Supervise the cues immediately before the labelled key, relation and value. For questions the last token is the value prompt. For internal values supervise the following suffix as a boundary. At fit time only, apply these four cue classes to other occurrences of the same markers in the training records. This allows the optional suffix to precede the answer field too. Conflicting positive classes abort fitting. The other content tokens are negatives. Ordinary prompt prefixes contribute negatives except for tokens already annotated as field cues. No token map, vocabulary list, reference examples or labels survive fitting.

Assign a one-hot four-dimensional target to each positive row and a zero vector to the background class. Give each of the five classes equal total weight, with $W_{ii}=1/n_{c(i)}$. Solve exactly once per seed in fp64, then cast the four fitted score columns to fp32.

$$
T=(X^\top W X+0.015 I)^{-1}X^\top W Y
$$

The fitted coefficients have shape $256\times4$. For Qwen the shared parameters use 16,384 bytes for the int64 permutation, 8,192 bytes for the fp32 signs and 4,096 bytes for the fp32 coefficients. The total is 28,672 bytes per fitted selector. The two ordinal address methods share the same selector for a seed. The selector adds zero bytes to a stream. It requires only frozen embedding rows and a local linear score, without a native decoder pass.

## Inference and limitations

A token receives the highest-scoring positive class if that score exceeds 0.55, with ties broken by column order (key, relation, value, boundary). Otherwise the token receives the background class. A parse requires exactly one cue for each of key, relation and value. Key and relation must each be followed by a background token. At STORE read contiguous background tokens from immediately after the value cue to the next classified cue or the end. Reject lengths outside 1–4. At READ require the value cue to be final and return no value positions. Ambiguous or missing required cues yield no parse. These rules, feature dimensions and thresholds are fixed before development or holdout scoring.

This is a learned marker classifier and a constrained relative parser. It can exploit stable field cues in the synthetic grammar. It does not establish semantic span discovery, generalization to arbitrary cue synonyms or speech-like syntax. A genuine content token that resembles a learned marker can cause a false boundary. Unrelated ordinary prompts are measured separately. Training accuracy is a fit diagnostic. The sealed role measurements decide whether the learned tags and relative parser transfer.

## Role recount

[The portable recount](audit_selector25.py) reads prediction rows after closure and reconstructs reference indices from the registered text and token books. Each distinct (operation, input) counts once per seed within each split for the 95% exact STORE and query gates. These include competitor facts and absent-key prompts. A rejected required parse is a miss. The descriptive strata instead retain all appearances within the matched primary factorial, excluding the additional competitor and absence checks. In particular, a question reused across value positions contributes to both matched conditions. Its length stratum is the associated answer length. These repeated counts provide no additional independent samples.

[Implementation](selector25.py) · [Synthetic tests](test_selector25.py) · [Audit tests](test_audit_selector25.py)
