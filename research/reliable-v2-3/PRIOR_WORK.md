# Related work and comparison scope

| Source | What the authors tested | Connection to this study |
|---|---|---|
| [Morrill and Zemel, DeltaNet-PC](https://arxiv.org/html/2610.15185v1) | Predictive coding derives a local update to sequence memory. Experiments include key–value pairs, sequences and capacity. | The v2.3 writer uses a frozen recursive ridge update. The experiment varies the read interface and requires the target to win in a frozen language model’s vocabulary. |
| [Lei et al., δ-mem](https://arxiv.org/html/2605.12357v2) | A compact online matrix updated by a delta rule supplies low-rank corrections to a frozen backbone's attention. The authors evaluate long-term memory tasks including MemoryAgentBench and LoCoMo. | Both approaches carry numerical state. The injection point, backbone, state layout and tasks differ. Their reported score multipliers do not provide a baseline on the crossed queries here. |
| [Grivas, Bogoychev and Lopez, Low-Rank Softmax Can Have Unargmaxable Classes in Theory but Rarely in Practice](https://arxiv.org/abs/2203.06462) | Geometry and algorithms for tokens that can never achieve argmax over a model’s output head. | This campaign asks about a bounded, query-dependent affine slice at a positive native margin. Failure to find a witness in that slice does not establish global unargmaxability of the token. |
| [Ai et al., MemoryBench](https://proceedings.mlr.press/v306/ai26e.html) | Multidomain, multilingual evaluation of continual learning from simulated user feedback in LLM systems. | Its learning and generalization tasks extend beyond synthetic single-token bindings. A measured comparison would require a compatible task definition, splits, disclosure of available history, and matched state and compute budgets. |

These are methodological comparisons. Only historical deployed readers, reciprocal or zero memory, intact Qwen and equal-byte token replay receive matched native measurements in the v2.3 primary protocol.
