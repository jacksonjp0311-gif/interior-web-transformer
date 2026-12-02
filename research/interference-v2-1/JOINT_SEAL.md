# Descriptive audit of joint crossed answers

This qualification recount checked 13,440 crossed rows in 140 complete native cells. In every completed cell, joint unrestricted recall, the transposed assignment/query statistic, all-four accuracy and signed D match the archived summaries. The two axes gave different joint rates in 37 cells. This offline audit adds a descriptive breakdown and preserves the original decision thresholds.

For each query, its actual key token identifies one of the presented fact statements. Its final token supplies the answer. The other assignment supplies the foil. The audit compares each swapped forecast with its twin’s actual correct-bank candidate logits, unrestricted winner and partition. D was computed both as the mean true-minus-foil logit and as the signed four-cell interaction. Presentation order was reconstructed from the frozen statement order. Neither scoring program is imported.

Each denominator below counts paired assignments within groups. Both queries refer to the same assignment and state. K0 and K1 are the semantic query indices. Earlier and later denote chronological fact presentation. The machine-readable receipt retains anonymous key token IDs and every paired assignment pattern.

| Panel | Seed | Condition | Only K0 / only K1 / both / neither, full | Only earlier / only later, full | Joint full | Joint 32-way | D | Unrestricted misses outside 32 |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| A | 201 | 2/0/immediate | 11 / 10 / 7 / 20 | 10 / 11 | 7/48 | 42/48 | 8.954 | 61/61 |
| A | 202 | 2/0/immediate | 12 / 10 / 5 / 21 | 11 / 11 | 5/48 | 44/48 | 10.050 | 64/64 |
| A | 201 | 2/32/competing | 11 / 10 / 6 / 21 | 11 / 10 | 6/48 | 42/48 | 8.777 | 63/63 |
| A | 202 | 2/32/competing | 11 / 8 / 6 / 23 | 10 / 9 | 6/48 | 43/48 | 9.758 | 65/65 |
| B | 201 | 2/0/immediate | 10 / 11 / 9 / 18 | 11 / 10 | 9/48 | 44/48 | 8.353 | 57/57 |
| B | 202 | 2/0/immediate | 7 / 14 / 10 / 17 | 10 / 11 | 10/48 | 44/48 | 9.837 | 55/55 |
| B | 201 | 2/32/competing | 10 / 11 / 9 / 18 | 11 / 10 | 9/48 | 44/48 | 8.165 | 57/57 |
| B | 202 | 2/32/competing | 7 / 13 / 11 / 17 | 9 / 11 | 11/48 | 43/48 | 9.312 | 54/54 |

## Anonymous matched examples

A and B refer to the two target IDs in the same group. Other numeric IDs are anonymous native vocabulary IDs. Each panel’s first archived group is shown at zero delay for its first seed. A rank of one is a native hit. The saved global winner, strongest rival and rank come from the original model run. The saved 32 logits permit an independent restricted reranking. They do not identify the semantics of a rival outside that pool.

**A, group 0.**

| Assignment | Key | Presentation | Target | Native | 32-way | Target rank | Strongest rival |
| ---: | --- | ---: | --- | --- | --- | ---: | --- |
| 0 | K0 (ID 93302) | 1 | A | other#54390 | A | 4 | other#54390 (outside_32) |
| 0 | K1 (ID 24227) | 2 | B | other#54390 | B | 2 | other#54390 (outside_32) |
| 1 | K0 (ID 93302) | 1 | B | other#54390 | B | 2 | other#54390 (outside_32) |
| 1 | K1 (ID 24227) | 2 | A | other#54390 | A | 5 | other#54390 (outside_32) |

**B, group 0.**

| Assignment | Key | Presentation | Target | Native | 32-way | Target rank | Strongest rival |
| ---: | --- | ---: | --- | --- | --- | ---: | --- |
| 0 | K0 (ID 16400) | 1 | A | other#1455 | A | 93 | other#1455 (outside_32) |
| 0 | K1 (ID 19256) | 2 | B | B | B | 1 | other#25898 (outside_32) |
| 1 | K0 (ID 16400) | 1 | B | other#69682 | B | 2 | other#69682 (outside_32) |
| 1 | K1 (ID 19256) | 2 | A | other#12999 | A | 40 | other#12999 (outside_32) |
