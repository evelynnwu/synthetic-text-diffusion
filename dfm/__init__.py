"""BabyLM discrete flow matching training and infilling."""

STANDARD_DFM_MODEL = "dfm/results"
STANDARD_DFM_SHA256 = "45cec32be47c40250ff4853a63e24b5079ea94637c538c4800302d6e7072b5d7"
SELECTED_SAMPLING = {"mask_rate": 0.32, "temperature": 1.0, "sampler": "sequential_word_joint"}
TOKEN_SAMPLER = "sequential_valid_token"
TOKEN_REVEAL_STEPS = 32
DEFAULT_CACHE_CAP = 10_000


def standard_pool_sampling(seed):
    return {**SELECTED_SAMPLING, "checkpoint_sha256": STANDARD_DFM_SHA256, "seed": seed}


def token_pool_sampling(seed, mask_rate):
    if not isinstance(mask_rate, (int, float)) or not 0 < mask_rate <= 1:
        raise ValueError("Token masking rate must be in (0, 1].")
    return {**standard_pool_sampling(seed), "sampler": TOKEN_SAMPLER, "mask_rate": mask_rate,
            "steps": TOKEN_REVEAL_STEPS}
