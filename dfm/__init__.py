"""BabyLM discrete flow matching training and infilling."""

STANDARD_DFM_MODEL = "dfm/results"
STANDARD_DFM_SHA256 = "45cec32be47c40250ff4853a63e24b5079ea94637c538c4800302d6e7072b5d7"
SELECTED_SAMPLING = {"mask_rate": 0.32, "temperature": 1.0, "sampler": "sequential_boundary_conditioned"}
LEGACY_POOL_SAMPLER = "sequential_word_joint"


def standard_pool_sampling(seed):
    return {**SELECTED_SAMPLING, "checkpoint_sha256": STANDARD_DFM_SHA256, "seed": seed}
