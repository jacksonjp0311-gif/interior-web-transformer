"""Frozen v1.8.0 constants. Change these only in a new preregistration commit.

The numbers are the decision rules. A later score must not edit them.
"""

VERSION = "1.8.0"
PARENT = "3295ec70d7192951c406c114f1ea4cfce5979a17"

# Independent context groups per split. Intervals resample groups, not token rows.
N_GROUPS = 8
N_CANDIDATES = 32
N_TEMPLATES = 4

# Panel seeds. The pool shuffle is independent of the four split seeds.
POOL_SEED = 180100
SEEDS = {"train": 180101, "dev": 180102, "A": 180103, "B": 180104}
FILENAMES = {
    "train": "train.json",
    "dev": "dev.json",
    "A": "qualification_A.json",
    "B": "qualification_B.json",
}

# Native margin. The Qwen GGUF head has no bias term; b is accepted and must be 0.
MIN_DENOM = 0.5
WIRING_ATOL = 1e-3
HEAD_AGREE_ATOL = 1e-4

# Competence and native gates. Oracles cannot satisfy these.
INTACT_COMPETENCE = 0.80
RESTRICTED_GATE = 0.50
UNRESTRICTED_GATE = 0.25
RETENTION = 0.80
LANGUAGE_NATS = 0.25

# Linear-probe positive controls. Failure is UNMEASURABLE, not "information absent".
PROBE_GROUP_MIN = 0.75
PROBE_TEMPLATE_MIN = 0.65
PROBE_IDENTITY_MIN = 0.65
CONTROL_IDENTITY_MIN = 1.0
CONTROL_NULL_MAX = 0.60
CONTROL_MARGIN = 0.15
RANDOM_REDRAWS = 32
RANDOM_SEED = 180201
PROBE_RIDGE = 0.0  # one shared scale, fit by least squares

# Causal restoration. final_norm and the last-layer residual are controls, not memory sites.
CAUSAL_FRACTION = 0.50
CAUSAL_R_MIN = 0.50
CAUSAL_MIN_SCORED = 6
RANDOM_R_MAX = 0.25
ZERO_MATCH_MAX = 0.25
WRONG_HISTORY_TRUE_MAX = 0.25
BOOTSTRAP = 10000
BOOTSTRAP_SEED = 180001

# Published block widths for the 40-layer decoder. Ends are partial sums, not a
# substitute for the loaded partition. The worker aborts if Surgery.blocks disagrees.
PUBLISHED_BLOCK_WIDTHS = (7, 7, 7, 7, 6, 6)


def published_ends():
    total = 0
    ends = []
    for width in PUBLISHED_BLOCK_WIDTHS:
        total += width
        ends.append(total)
    return tuple(ends)


SPLICE_LAYERS = published_ends()[:-1]
LAST_LAYER = published_ends()[-1]
ORACLE_SITES = ("final_norm", f"L{LAST_LAYER}.post_mlp")
QUALIFYING_SITES = tuple(f"L{n}.post_mlp" for n in SPLICE_LAYERS)
DIFFERENCE_LAYERS = (7, 34)
MULTI_POSITION_LAYER = 34

# Bridge budget. Used only after a qualifying site passes on development.
BRIDGE_STEPS = 4
BRIDGE_LR = 0.05
BRIDGE_SEED = 180301
BRIDGE_RANK = 4
BRIDGE_DELTA = 1.0
BRIDGE_LAMBDAS = (0.25, 0.5)
BRIDGE_MU = 0.25
BRIDGE_NU = 0.5

# Resource ceiling for the model worker. Replay and unit tests are outside it.
DEV_SECONDS = 3600
SEAL_SECONDS = 1800
CPU_THREADS = 8
RESERVE_SECONDS = 90

MODEL_SHA256 = "671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7"
SOURCE_SHA = {
    "surgery.py": "f7d106faf108452bfa85f99dea708baab9391e1154efb8c633b5a067eb0fb608",
    "qwen_gguf.py": "1b0abdfb2ea6dac48cdc2e029bf51fef648da41d7c3e0e62b1b0670c8832fc59",
    "gguf_weights.py": "2b2738bbf87f8fb646bea0cde1f764b086f4cc9e6000f3ace91710d78387239f",
}
ADAPTER_SHA = "c63c3d5aa72f6f6dc964585b8876d6024cab8b4c44eb1cb045f8b40477378cc9"
GGML_SHA = "645538131f61107314a1fb38ee43b392ce76a16d1a6811f065b693c9552d8e18"


def site_role(name):
    """Return oracle, qualifying, or diagnostic. Only qualifying can license a bridge."""
    if name in ORACLE_SITES:
        return "oracle"
    if name in QUALIFYING_SITES:
        return "qualifying"
    return "diagnostic"
