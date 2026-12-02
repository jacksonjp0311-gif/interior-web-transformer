# v2.0 resource and reset report

## Guarded CPU campaign

The 2 supervised CPU stages used **3,431.062 seconds** of elapsed time (57.18 minutes), 21,620.656 aggregate CPU seconds and a peak measured resident working set of **19,460,186,112 bytes (18.124 GiB)**. The budget was 5,400 wall seconds per stage, 10,800 total, eight logical CPUs at a time, 48 GiB measured memory and 1 GiB of shared output. The guard measured worker activity including setup and checkpoint loading. [Preregistration](PREREGISTRATION.md) · [Supervisor](guard20.py)

| Stage | Guard status | Logical CPUs | Wall s | CPU s | Peak bytes | Cumulative output bytes before receipt |
|---|---|---|---|---|---|---|
| Development | complete | 8 | 1575.937 | 9551.000 | 19,460,186,112 | 44,492,743 |
| Qualification | complete | 8 | 1855.125 | 12069.656 | 19,239,313,408 | 53,015,664 |

CPU seconds include all threads in the worker process tree and the supervisor. The memory guard sampled aggregate working sets roughly every 0.20 seconds and recorded individual process peaks where available. Short-lived peaks can fall between samples. Output counts include private checkpoints and logs written under the shared campaign directory. [Development guard receipt](results/fit/resource.json) · [Qualification guard receipt](results/seal/resource.json)

## Reset validation

Reset apparatus **PASS**. The same 10-token query was scored from position zero after each of two distinct training histories. An independent call to the original decoder with ordinary memory disabled provided the reference over all 248,320 logits. The maximum difference *between* the two history-conditioned reset runs was 0 at tolerance 0.001.

| Prior history | History tokens | Max logit difference | Max attention output difference | Max convolution output difference | Reference winner matched |
|---|---|---|---|---|---|
| 1 | 5 | 0 | 0 | 0 | yes |
| 2 | 5 | 0 | 0 | 0 | yes |

The checker observed 10 attention layers and 30 convolutional DeltaNet layers. Its trace-valid flag requires causal attention over the reset query only, present-chunk convolution with causal zero padding, and fresh zero-valued recurrent states of the reference shapes. The output comparison evaluates the original normalized vocabulary head on the resulting residual. The public receipt does not contain individual L40 residual vectors, convolution tensors or recurrent trajectories. [Reset receipt](results/fit/reset.json) · [Executed controls](runtime20.py)

## Frozen state and measured paths

Both the associative matrix and the original packet bank occupy 524,288 persistent bytes per stream at this width. The new state is 2,048 × 64 fp32. The original Q4_K_M checkpoint is 20,419,565,568 bytes on disk and the reusable native fp32 output matrix is 2,034,237,440 bytes in RAM. These are distinct quantities. The cached head was unpacked once per available runtime (fit 0.844 s, seal 0.922 s). [Pinned GGUF size](../../evidence/binding_v1_7/REVIEW_REPLAY.md) · [Memory interface](memory20.py)

The registered rank-16 maps contribute 231,424 trainable coefficients before scalar gates. With the shared gain and the enabled gates, each delta-linear or ungated-write fit contains 233,474 trainable parameters; each delta-gated or additive-gated fit contains 235,523. These counts follow the published module dimensions. The fixed randomized shared key projection is an additional 524,288-byte buffer per fit. The model file, shared weights, live per-stream state and offline feature caches have different lifetimes. The worker verifies the original GGUF, historical adapter, GGML library and loader sources before use. Each available runtime receipt records **zero** native parameters requiring gradients. AdamW was constructed exclusively on each new Memory module’s own parameters. These are source and execution checks on the frozen-base condition. [Training implementation](fit20.py) · [Parameter definitions](memory20.py)

| Stage | Measured path | Batched calls | Lanes or head vectors | Token positions or head vectors | Wall s |
|---|---|---|---|---|---|
| Development | 40-layer current-chunk features | 12 | 53 | 437 | 151.049 |
| Development | First-layer contextual STORE | 20 | 173 | 865 | 6.783 |
| Development | Historical frozen graft query | 6 | 72 | 720 | 121.220 |
| Development | Historical frozen graft STORE | 3 | 24 | 120 | 45.859 |
| Development | 40-layer ordinary Qwen context | 30 | 194 | 4,370 | 629.719 |
| Development | RMSNorm and full vocabulary head | 2161 | 13,900 | 13,900 | 324.508 |
| Development | 40-layer disabled-memory queries | 2 | 2 | 20 | 16.813 |
| Development | Independent original decoder and head | 1 | 1 | 10 | 12.172 |
| Qualification | 40-layer current-chunk features | 57 | 156 | 1,467 | 704.639 |
| Qualification | First-layer contextual STORE | 95 | 454 | 2,270 | 26.581 |
| Qualification | Historical frozen graft query | 16 | 148 | 1,480 | 272.986 |
| Qualification | Historical frozen graft STORE | 12 | 54 | 270 | 124.748 |
| Qualification | 40-layer ordinary Qwen context | 18 | 136 | 3,900 | 427.018 |
| Qualification | RMSNorm and full vocabulary head | 1056 | 8,412 | 8,412 | 226.453 |

First-layer STORE counts current-chunk token positions through one causal block. Current-chunk features, ordinary context and historical adapter paths run the full decoder. The independent reference also runs the native head over the whole reset sequence; historical STORE and query paths score the last position internally. The standalone head entry counts already prepared residual vectors. Adding all positions together would mix quantities with different costs. Timings exclude optimizer operations, statistics and disk I/O outside the named method. [Development runtime](results/fit/runtime_resource.json) · [Qualification runtime](results/seal/runtime_resource.json)

## Fitting and group-batched evaluation

The archived fit log contains 512 optimizer steps across 8 architecture–seed fits. Their recorded intervals sum to 994.528 seconds. Step intervals include their own forwards and backward passes and overlap the runtime path timings above. Teacher and current-chunk caches are private development aids. [Training records](results/fit/training.jsonl)

| Architecture | Seed | Observed steps | Step wall s |
|---|---|---|---|
| additive-gated | 201 | 64 | 53.561 |
| additive-gated | 202 | 64 | 53.374 |
| delta-gated | 201 | 64 | 53.410 |
| delta-gated | 202 | 64 | 52.879 |
| delta-linear | 201 | 64 | 352.927 |
| delta-linear | 202 | 64 | 321.626 |
| ungated-write | 201 | 64 | 54.032 |
| ungated-write | 202 | 64 | 52.719 |

For the new memory, group-batched evaluation intervals include storage, four query controls, geometry and score extraction. A fresh chunk-feature cache is marked cold even when the model weights and the OS page cache are already resident. Separate ordinary and historical entries measure their registered forward controls. Decisions count requested assignments and queries per timed call.

| Stage | Measured workload | Timing records | Decisions | Wall s |
|---|---|---|---|---|
| Development | Historical bank with three interventions | 2 | 24 | 167.088 |
| Development | Intact and equal-byte replay | 2 | 24 | 58.344 |
| Development | Shared same-chunk cache | 80 | 896 | 186.187 |
| Qualification | Cold chunk-feature cache | 12 | 224 | 437.340 |
| Qualification | Historical bank with three interventions | 4 | 48 | 325.632 |
| Qualification | Intact and equal-byte replay | 10 | 128 | 341.500 |
| Qualification | Shared same-chunk cache | 56 | 1824 | 462.277 |

## Uncached, single-stream deployment

Panel A reported COMPLETE. Panel B reported COMPLETE. An uncached correct-bank stream used one frozen group per panel, one single-fact and one two-fact instance, one lane, and a single repetition. All four methods received the same actual facts and query. The selected seed was 201. There were no additional warm-up trials. The checkpoint and frozen head were already resident after qualification.

| Panel | Task | Method | STORE s | READ s | End to end s | Retained payload bytes | Native hit |
|---|---|---|---|---|---|---|---|
| A | single | associative | 0.1477 | 9.3235 | 9.4711 | 524,288 | no |
| A | single | historical | 6.6833 | 10.2043 | 16.8876 | 524,288 | no |
| A | single | intact | 0.0000 | 11.0026 | 11.0026 | 20 | yes |
| A | single | replay | 0.0002 | 10.9941 | 10.9943 | 524,288 | yes |
| A | crossed | replay | 0.0001 | 12.1229 | 12.1230 | 524,288 | yes |
| A | crossed | intact | 0.0000 | 12.7660 | 12.7660 | 40 | yes |
| A | crossed | historical | 12.8418 | 8.3494 | 21.1912 | 524,288 | no |
| A | crossed | associative | 0.2840 | 7.6572 | 7.9412 | 524,288 | no |
| B | single | associative | 0.1579 | 8.2776 | 8.4355 | 524,288 | no |
| B | single | historical | 6.2083 | 7.7327 | 13.9410 | 524,288 | no |
| B | single | intact | 0.0000 | 9.6426 | 9.6426 | 20 | yes |
| B | single | replay | 0.0001 | 9.7607 | 9.7608 | 524,288 | yes |
| B | crossed | replay | 0.0001 | 11.0056 | 11.0056 | 524,288 | yes |
| B | crossed | intact | 0.0000 | 11.0710 | 11.0711 | 40 | yes |
| B | crossed | historical | 12.1363 | 8.0517 | 20.1880 | 524,288 | no |
| B | crossed | associative | 0.3085 | 7.8107 | 8.1191 | 524,288 | yes |

STORE includes state creation. READ includes the full native output head. Intact STORE measured 29–36 microseconds before rounding. The batched reference evaluator shared a native forward when intact and replay tokens were identical. The live benchmark timed both requests separately. The historical arm uses one actual correct-bank path. Intact history stores a variable-size uint32 payload. Equal-byte replay reserves the bank budget, including its eight-byte header, and replays the retained tokens into an ordinary native context. Method order reverses for the second task. These individual measurements support a case-by-case comparison. Hardware, input lengths and cache conditions limit any inference about serving throughput. [Panel A timing](results/seal/deployment_A.json) · [Panel B timing](results/seal/deployment_B.json)

## Workstation and reproduction

The study workstation reported an AMD Ryzen AI Max+ 395, 16 physical cores and 32 logical CPUs, 132,766,306,304 bytes of system memory as reported by Windows, and Windows 11 Pro build 26300. The worker used Python 3.12.10, CPU PyTorch 2.15.0 and NumPy 2.5.4. The separate Python 3.12.10 supervisor used psutil 7.2.2. Worker configuration sets deterministic algorithms and one PyTorch interop thread. The hard affinity limit applies even where the library can otherwise use more threads. Model-free replay uses archived ranks, candidate logits and numeric receipts. A full forward replay requires the same local quantized assets and loader. [Reproduction](REPLAY.md) · [Runtime scope](RUNTIME.md)
