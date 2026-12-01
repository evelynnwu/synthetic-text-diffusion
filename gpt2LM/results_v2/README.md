# GPT-2 v2 pretraining results

The matrix is in progress, with 41 of 45 checkpoints finalized. Each width and data condition uses the peak LR selected by lowest dev loss on seed 11. Seeds 22 and 33 use that same LR, with a 20-epoch training cap and checkpoint selection by dev loss.

Each run folder includes its config, epoch metrics, and selected checkpoint summary. The [selection record](lr_selection.json) tracks finalized and pending runs. The [weights manifest](weights_manifest.json) lists the release asset paths and SHA-256 digests. Asset names replace each slash in the repository path with two underscores.

To download a checkpoint with the GitHub CLI, use its asset name and write it to the corresponding run directory.

```sh
gh release download model-weights-v2 \
  --pattern 'gpt2LM__results_v2__width256__synth50__seed22__pretrain__best_model__model.safetensors' \
  --output gpt2LM/results_v2/width256/synth50/seed22/pretrain/best_model/model.safetensors
```
