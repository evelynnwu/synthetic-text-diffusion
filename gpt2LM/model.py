import json

from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel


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


def prune_redundant_export_metadata(model_dir, model_config):
    generation_path = model_dir / "generation_config.json"
    if generation_path.is_file():
        saved = GenerationConfig.from_pretrained(model_dir, local_files_only=True)
        if saved == GenerationConfig.from_model_config(model_config):
            generation_path.unlink()

    special_tokens_path = model_dir / "special_tokens_map.json"
    tokenizer_config_path = model_dir / "tokenizer_config.json"
    if special_tokens_path.is_file() and tokenizer_config_path.is_file():
        special_tokens = json.loads(special_tokens_path.read_text(encoding="utf-8"))
        tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
        if all(tokenizer_config.get(name) == value for name, value in special_tokens.items()):
            special_tokens_path.unlink()
