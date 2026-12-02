from pathlib import Path
from tempfile import TemporaryDirectory
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast

from gpt2LM.data import DEFAULT_TOKENIZER_PATH, DEFAULT_TOKENIZER_SHA256, REPO_ROOT, load_babylm_splits

tokenizer = Tokenizer(models.BPE())

# During training, tokenize the first word as if it follows a space.
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)

tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=8192,
    special_tokens=["[PAD]", "[MASK]", "[EOS]"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)

# raw text of the train split only (same split Trainer uses, so val/test never shape the vocab)
train_texts = load_babylm_splits()["train"]
tokenizer.train_from_iterator(train_texts, trainer=trainer)

# Project models use the exported vocabulary with prefix-space disabled.
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
fast_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer, pad_token="[PAD]", mask_token="[MASK]", eos_token="[EOS]",
)
output_dir = REPO_ROOT / DEFAULT_TOKENIZER_PATH
output_dir.mkdir(exist_ok=True)
with TemporaryDirectory(dir=output_dir) as staging:
    fast_tokenizer.save_pretrained(staging)
    for name in DEFAULT_TOKENIZER_SHA256:
        (Path(staging) / name).replace(output_dir / name)
