# Descriptive audit of joint crossed answers

This development recount checked 3,840 crossed rows in 120 complete native cells. In every completed cell, joint unrestricted recall, the transposed assignment/query statistic, all-four accuracy and signed D match the archived summaries. The two axes gave different joint rates in 5 cells. This offline audit adds a descriptive breakdown and preserves the original decision thresholds.

For each query, its actual key token identifies one of the presented fact statements. Its final token supplies the answer. The other assignment supplies the foil. The audit compares each swapped forecast with its twin’s actual correct-bank candidate logits, unrestricted winner and partition. D was computed both as the mean true-minus-foil logit and as the signed four-cell interaction. Presentation order was reconstructed from the frozen statement order. Neither scoring program is imported.

Each denominator below counts paired assignments within groups. Both queries refer to the same assignment and state. K0 and K1 are the semantic query indices. Earlier and later denote chronological fact presentation. The machine-readable receipt retains anonymous key token IDs and every paired assignment pattern.

| Panel | Seed | Condition | Only K0 / only K1 / both / neither, full | Only earlier / only later, full | Joint full | Joint 32-way | D | Unrestricted misses outside 32 |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| dev | 201 | 2/0/immediate | 7 / 6 / 0 / 3 | 6 / 7 | 0/16 | 14/16 | 8.239 | 19/19 |
| dev | 202 | 2/0/immediate | 6 / 6 / 0 / 4 | 6 / 6 | 0/16 | 16/16 | 9.424 | 20/20 |
| dev | 201 | 2/32/competing | 6 / 5 / 0 / 5 | 5 / 6 | 0/16 | 14/16 | 7.998 | 21/21 |
| dev | 202 | 2/32/competing | 7 / 6 / 0 / 3 | 6 / 7 | 0/16 | 16/16 | 9.243 | 19/19 |

## Anonymous matched examples

A and B refer to the two target IDs in the same group. Other numeric IDs are anonymous native vocabulary IDs. Each panel’s first archived group is shown at zero delay for its first seed. A rank of one is a native hit. The saved global winner, strongest rival and rank come from the original model run. The saved 32 logits permit an independent restricted reranking. They do not identify the semantics of a rival outside that pool.

**dev, group 4.**

| Assignment | Key | Presentation | Target | Native | 32-way | Target rank | Strongest rival |
| ---: | --- | ---: | --- | --- | --- | ---: | --- |
| 0 | K0 (ID 56780) | 2 | A | A | A | 1 | other#4593 (outside_32) |
| 0 | K1 (ID 3925) | 1 | B | other#40289 | B | 63 | other#40289 (outside_32) |
| 1 | K0 (ID 56780) | 2 | B | other#40289 | B | 15 | other#40289 (outside_32) |
| 1 | K1 (ID 3925) | 1 | A | A | A | 1 | other#799 (outside_32) |
