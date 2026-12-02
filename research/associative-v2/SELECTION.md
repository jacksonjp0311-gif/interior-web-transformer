# Frozen development selection

The four new architectures each completed 64 optimizer steps for seeds 201 and 202. The preregistered rule selected the **additive writer with a gated read**. Both seeds cleared the initial development criterion and the ordinary-language criterion. The full development criterion failed. The selection is fixed for both untouched evaluation panels. [Decision](results/fit/selection.json) · [Checkpoint digests](results/freeze.json)

An independent implementation recovered the chosen arm and all 40 development cells from 896 raw memory trials, 24 reference trials and 128 language observations. The two selected local CPU state files have distinct SHA-256 digests. All newly trained tensor files stay local. [Selection recount](results/fit_recount.json) · [Training and checkpoint digests](results/private_checkpoint_sha256.json)

An additional training-arithmetic check flagged a difference between the logged native cross-entropy and a reconstruction from separately computed float32 log partitions. Its first flagged batch differs by about 0.000039 nats. The frozen implementation and original logs preserve that failed check. Selection uses development predictions, which the independent recount reproduced. [Original audit](audit_training20.py) · [Development predictions](results/fit/development.jsonl)
