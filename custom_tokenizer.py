from pathlib import Path
from tempfile import TemporaryDirectory
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast

from gpt2LM.data import DEFAULT_TOKENIZER_PATH, DEFAULT_TOKENIZER_SHA256, REPO_ROOT, load_babylm_splits

tokenizer = Tokenizer(models.BPE()) # BPE stands for Byte-Pair encoding

""" BPE: BPE starts from a vocab of characters/bytes. While our vocab is smaller than desired, we repeatedly merged based on the frequency of adjacent pairs (and add as a new token)
    (for example if (e s) appears 6 times and (l o) appears 8, we merge (l o) into (lo) as one token)"""

# we add a prefix space to the beginning of the sentence, since our phrases are short, and we want "Good morning, have a Good day" to store both Goods the same
"""
Example pre-tokenization: "Hello there, it's 2026!\nOkay."
→ ['ĠHello', 'Ġthere', ',', 'Ġit', "'s", 'Ġ2026', '!', 'Ċ', 'Okay', '.']"""
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True) 
# add_prefix_space = True also means that decoded text will start with a space, so we should call .strip() on decoded samples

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
