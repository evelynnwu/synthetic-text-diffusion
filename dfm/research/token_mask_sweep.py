"""Match the final token-change rate of the released word-infill pools."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from dfm import STANDARD_DFM_SHA256, TOKEN_REVEAL_STEPS, TOKEN_SAMPLER
from dfm.baseline import load_standard_model
from dfm.research.word_joint_sweep import probe_losses
from dfm.sampling import generate_token_batches
from gpt2LM.artifacts import write_json
from gpt2LM.data import load_tokenizer


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "results/width256_synthetic_20261130_195026_kJdTfT/pool_metadata"
SEEDS = (11, 22, 33)
PPL_RATIO_CAP = 1.2


@torch.inference_mode()
def run(output):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model, _ = load_standard_model(device)
    sampler = copy.deepcopy(model).to(dtype=dtype) if device.type == "cuda" else model
    tokenizer = load_tokenizer()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    with np.load(HERE / "observations.npz", allow_pickle=False) as archive:
        source = torch.tensor(archive["source_tokens"], dtype=torch.long)
        probes = torch.tensor(archive["probe_masks"], dtype=torch.bool, device=device)
    probe_rate = manifest["probe_mask_rate"]
    original = probe_losses(model, source.to(device), probes, probe_rate, tokenizer.mask_token_id, 64)
    draws = np.random.default_rng(manifest["bootstrap_seed"]).integers(
        len(source), size=(manifest["bootstrap_draws"], len(source)))
    seq_len = source.shape[1]
    reference = {str(seed): json.loads((REFERENCE / f"seed{seed}/summary.json").read_text())["train_changed_token_rate"]
                 for seed in SEEDS}
    target = sum(reference.values()) / len(reference)
    results = {}

    def measure(count):
        if count in results:
            return
        rate = count / seq_len
        masked, by_seed = 0, {}
        changes, losses = [], []
        for seed in SEEDS:
            seed_changes, seed_blocks = [], []
            generated = generate_token_batches(sampler, source.split(64), tokenizer, device, seed,
                                               mask_rate=rate, include_masks=True)
            for real, filled, mask in generated:
                masked += mask.sum().item()
                seed_changes.append(real.ne(filled).float().mean(dim=1).cpu().numpy())
                seed_blocks.append(filled)
            seed_changes = np.concatenate(seed_changes)
            by_seed[str(seed)] = float(seed_changes.mean())
            changes.append(seed_changes)
            losses.append(probe_losses(model, torch.cat(seed_blocks), probes, probe_rate, tokenizer.mask_token_id, 64))
        denominator = source.numel() * len(SEEDS)
        changed = np.mean(changes, axis=0, dtype=np.float64)
        generated_loss = np.mean(losses, axis=0)
        delta = generated_loss - original
        ppl_ci = np.exp(np.quantile(generated_loss[draws].mean(axis=1), (0.025, 0.975))).tolist()
        ratio_ci = np.exp(np.quantile(delta[draws].mean(axis=1), (0.025, 0.975))).tolist()
        row = {"mask_budget": count, "requested_mask_rate": rate, "realized_mask_rate": masked / denominator,
               "changed_token_rate": float(changed.mean()), "changed_token_rate_by_seed": by_seed,
               "dfm_masked_ppl": float(np.exp(generated_loss.mean())), "dfm_masked_ppl_ci95": ppl_ci,
               "dfm_masked_ppl_ratio": float(np.exp(delta.mean())), "dfm_masked_ppl_ratio_ci95": ratio_ci}
        results[count] = row
        print(json.dumps(row), flush=True)

    def gap(count):
        return abs(results[count]["changed_token_rate"] - target)

    def select():
        passing = [count for count, row in results.items() if row["dfm_masked_ppl_ratio"] < PPL_RATIO_CAP]
        return min(passing, key=gap) if passing else None

    for rate in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        measure(round(rate * seq_len))
    if select() is None:
        raise ValueError("The masking grid contains no setting below the perplexity-ratio cap.")
    while True:
        previous = select()
        for count in range(max(1, previous - 3), min(seq_len, previous + 3) + 1):
            measure(count)
        selected = select()
        if selected == previous:
            break
    write_json(output, {
        "sampler": TOKEN_SAMPLER, "checkpoint_sha256": STANDARD_DFM_SHA256, "temperature": 1.0,
        "steps": TOKEN_REVEAL_STEPS, "valid_tokens": "nonspecial tokenizer IDs, for both masking and sampling",
        "reference": "released cosine32 word-infill training pools",
        "reference_changed_token_rate_by_seed": reference, "target_changed_token_rate": target,
        "calibration_source": "dfm/research/observations.npz:source_tokens (saved BabyLM dev blocks)",
        "development_blocks": len(source), "sampling_seeds": SEEDS, "batch_size": 64,
        "probe_mask_rate": probe_rate, "probe_seeds": manifest["probe_seeds"],
        "original_dfm_masked_ppl": float(np.exp(original.mean())),
        "dfm_masked_ppl_ratio_cap": PPL_RATIO_CAP,
        "bootstrap_draws": len(draws), "bootstrap_seed": manifest["bootstrap_seed"],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__), "sampling_precision": str(dtype).removeprefix("torch."),
        "candidates": [results[count] for count in sorted(results)], "selected": results[selected],
        "closest_change_rate_without_cap": results[min(results, key=gap)],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "valid_token_mask_sweep.json")
    run(parser.parse_args().output)
