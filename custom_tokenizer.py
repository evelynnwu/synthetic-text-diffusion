from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

from gpt2LM.data import load_babylm_splits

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

Path("tokenizer").mkdir(exist_ok=True)
tokenizer.save("tokenizer/babylm_bpe_8k.json")