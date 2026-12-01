# How this experiment relates to prior work

Yang, Kautz and Hatamizadeh combine a delta update with a forgetting gate in a recurrent linear-attention layer. That distinction motivates measuring correction at the addressed key separately from collateral change at a different key. Here the intervention concerns an added packet bank at the boundaries between frozen Qwen layer blocks. [Gated Delta Networks](https://arxiv.org/abs/2412.06464)

Hatamizadeh, Choi and Kautz give erasure and writing separate channel-wise controls. Our bounded directional control uses a scalar correction coefficient. Its exact addressed-error and collateral identities apply before any cap or extra forgetting. [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791)

Lee and colleagues report concentrated writes and reads alongside cross-fact coupling in pretrained fixed-state memories. Crossed assignments and single-value edits in this study likewise ask whether changing one association changes retrieval of its neighbor. [How Linear Attention Remembers](https://arxiv.org/abs/2609.33093)

Boesch and Wee isolate local convolution, transition structure and decay under matched state budgets. Their distance curriculum motivates registering a separate development gate at each difficulty and reporting seed limits. Their training results do not establish that the same curriculum will work on this frozen Qwen graft. [Matched-state decomposition and curriculum](https://arxiv.org/abs/2609.16183)

Song studies how local token mixing affects the key and value used for recurrent updates. Here we distinguish construction of the local features from the directional update that acts on them. The cited sliding-window model is a different architecture and was not evaluated in this campaign. [SWGDN](https://arxiv.org/abs/2611.33257)
