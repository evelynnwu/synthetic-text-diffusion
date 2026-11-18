from transformers import GPT2Config, GPT2LMHeadModel

def build_model(config, tokenizer):
    model_config = GPT2Config(
        **config["model"],
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=None,
        use_cache=False,
    )

    return GPT2LMHeadModel(model_config)