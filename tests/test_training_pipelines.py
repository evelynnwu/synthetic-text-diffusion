import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

import replicate_babylm as replication
from gpt2LM import train as project_train
from gpt2LM.data import (
    DATASET,
    DATASET_REVISION,
    DEFAULT_TOKENIZER_PATH,
    DEFAULT_TOKENIZER_SHA256,
    REPO_ROOT,
    load_babylm_splits,
    load_tokenizer,
)
from gpt2LM.mixed_data import MixedSampler, prepare_mixed_data
from gpt2LM.trainer import Trainer


class TrainingTests(unittest.TestCase):
    def test_mixed_sampler_matches_real_epoch_size_and_is_reproducible(self):
        for percent, synthetic_count in ((30, 6), (50, 10), (70, 14)):
            with self.subTest(percent=percent):
                sampler = MixedSampler(20, 4, 22, percent)
                repeat = MixedSampler(20, 4, 22, percent)
                for _ in range(2):
                    indices = list(sampler)
                    self.assertEqual(indices, list(repeat))
                    self.assertEqual(len(indices), 20)
                    real = [index for index in indices if index < 20]
                    synthetic = [index for index in indices if index >= 20]
                    self.assertEqual(len(real), 20 - synthetic_count)
                    self.assertEqual(len(real), len(set(real)))
                    self.assertEqual(len(synthetic), synthetic_count)
                    self.assertEqual(set(synthetic), {20, 21, 22, 23})
        with self.assertRaises(ValueError):
            MixedSampler(num_real=20, num_synthetic=0, seed=22)

    def test_project_split_verifies_ordered_corpus_before_splitting(self):
        lines = ["first", "second", "third"]
        digest = hashlib.sha256()
        for line in lines:
            digest.update(len(line).to_bytes(8, "big"))
            digest.update(line.encode("utf-8"))
        with (
            patch("gpt2LM.data.DATASET_TEXT_SHA256", digest.hexdigest()),
            patch("gpt2LM.data.load_dataset", return_value={"train": {"text": lines}}) as download,
        ):
            splits = load_babylm_splits(chunk_lines=1)
            download.assert_called_once_with(DATASET, revision=DATASET_REVISION)
            download.return_value = {"train": {"text": list(reversed(lines))}}
            with self.assertRaisesRegex(ValueError, "row order differs from pinned revision"):
                load_babylm_splits()
        self.assertEqual(
            sorted(line for lines in splits.values() for line in lines),
            lines,
        )

    def test_bundled_tokenizer_rejects_changed_content(self):
        for name in DEFAULT_TOKENIZER_SHA256:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shared = root / DEFAULT_TOKENIZER_PATH
                shared.mkdir()
                for filename in DEFAULT_TOKENIZER_SHA256:
                    source = REPO_ROOT / DEFAULT_TOKENIZER_PATH / filename
                    (shared / filename).write_bytes(source.read_bytes())
                (shared / name).write_text("{}", encoding="utf-8")
                with (
                    patch("gpt2LM.data.REPO_ROOT", root),
                    self.assertRaisesRegex(ValueError, "bundled BabyLM tokenizer has changed"),
                ):
                    load_tokenizer()

    def test_invalid_synthetic_inputs_fail_before_corpus_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.npy"
            config = {
                "data": {"seq_len": 128, "synthetic_path": path},
                "training": {"batch_size": 2},
            }
            invalid_arrays = (
                (np.zeros((0, 128), dtype=np.int32), "nonempty integer array"),
                (np.zeros((1, 127), dtype=np.int32), "nonempty integer array"),
                (np.zeros((1, 128), dtype=np.float32), "nonempty integer array"),
                (
                    np.full((1, 128), 8192, dtype=np.int32),
                    "outside the shared vocabulary",
                ),
            )
            with patch("gpt2LM.data.load_dataset") as download:
                for array, message in invalid_arrays:
                    with self.subTest(shape=array.shape, dtype=array.dtype):
                        np.save(path, array)
                        with self.assertRaisesRegex(ValueError, message):
                            prepare_mixed_data(config)
                with path.open("wb") as file:
                    np.savez(file, blocks=np.zeros((1, 128), dtype=np.int32))
                with self.assertRaisesRegex(ValueError, "single NumPy array"):
                    prepare_mixed_data(config)
                download.assert_not_called()

    def test_best_checkpoint_survives_early_stopping_and_failed_save(self):
        config = {
            "training": {
                "learning_rate": 0.001,
                "weight_decay": 0.0,
                "gradient_accumulation_steps": 1,
                "max_epochs": 10,
                "early_stopping_patience": 3,
            },
        }
        model = GPT2LMHeadModel(GPT2Config(vocab_size=8, n_embd=8, n_layer=1, n_head=1))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("torch.cuda.is_available", return_value=False),
        ):
            root = Path(directory)
            output = root / "run"
            best_checkpoint = root / "best.pt"
            trainer = Trainer(model, [], [], config, output)
            with (
                patch.object(trainer, "train_one_epoch", return_value=1.0),
                patch.object(
                    trainer, "evaluate", side_effect=[1.1, 1.0, 1.1, 1.2, 1.3]
                ),
            ):
                trainer.fit(best_checkpoint)

            def interrupted_save(_checkpoint, temporary_path):
                temporary_path.write_bytes(b"partial checkpoint")
                raise OSError("interrupted write")

            with (
                patch("gpt2LM.trainer.torch.save", side_effect=interrupted_save),
                self.assertRaisesRegex(OSError, "interrupted write"),
            ):
                trainer.save_checkpoint(best_checkpoint, 5, 1.0, 1.4)
            self.assertFalse(best_checkpoint.with_suffix(".tmp").exists())
            trainer.load_checkpoint(best_checkpoint)
            self.assertEqual(trainer.start_epoch, 2)
            self.assertEqual(trainer.best_val_loss, 1.0)
            self.assertEqual(list(root.rglob("*.pt")), [best_checkpoint])

    def test_project_run_delivers_only_export_and_run_records(self):
        config = {
            "model": {"n_embd": 8, "n_layer": 1, "n_head": 1, "n_positions": 16},
            "data": {"dataset_name": DATASET, "seq_len": 3},
            "training": {
                "seed": 11,
                "learning_rate": 0.001,
                "weight_decay": 0.0,
                "gradient_accumulation_steps": 1,
                "max_epochs": 1,
                "early_stopping_patience": 3,
            },
        }
        tokenizer = load_tokenizer()
        loader = torch.utils.data.DataLoader(torch.tensor([[1, 2, 3]]), batch_size=1)
        loaders = {"train": loader, "val": loader, "test": loader}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            configs = root / "configs"
            configs.mkdir()
            replication.write_json(configs / "model256.json", config)
            with (
                patch.object(project_train, "PACKAGE_DIR", root),
                patch.object(project_train, "prepare_data", return_value=(tokenizer, loaders)),
                patch("sys.argv", ["train", "--output-dir", str(output)]),
                patch("torch.cuda.is_available", return_value=False),
                patch("gpt2LM.trainer.torch.save", wraps=torch.save) as save_checkpoint,
            ):
                project_train.main()
            save_checkpoint.assert_called_once()
            working_file = save_checkpoint.call_args.args[1]
            self.assertFalse(working_file.is_relative_to(output))
            self.assertFalse(working_file.parent.exists())
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"best_model", "config.json", "metrics.jsonl", "summary.json"},
            )
            export = output / "best_model"
            self.assertEqual(
                {path.name for path in export.iterdir()},
                {"config.json", "model.safetensors"},
            )
            run_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(run_config["data"]["tokenizer_path"], DEFAULT_TOKENIZER_PATH)
            bundled = replication.prepare_qqp_model(export, root / "upstream")
            reloaded_tokenizer = AutoTokenizer.from_pretrained(bundled, local_files_only=True)
            self.assertEqual(reloaded_tokenizer.get_vocab(), tokenizer.get_vocab())
            self.assertEqual(reloaded_tokenizer.special_tokens_map, tokenizer.special_tokens_map)
            self.assertEqual(
                (bundled / "model.safetensors").read_bytes(),
                (export / "model.safetensors").read_bytes(),
            )


class ReplicationTests(unittest.TestCase):
    def test_export_recovers_recorded_dataset_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "upstream"
            output = Path(directory) / "delivery"
            experiment = run / "experiments" / replication.DATASET
            source_checkpoint = experiment / "checkpoints" / "epoch_100M" / "latest_student.pt"
            source_checkpoint.parent.mkdir(parents=True)
            model_config = GPT2Config(vocab_size=8, n_embd=8, n_layer=1, n_head=1)
            model_config.save_pretrained(run / "configs" / replication.DATASET)
            torch.save(GPT2LMHeadModel(model_config).state_dict(), source_checkpoint)
            tokenizer_dir = run / "tokenizers" / replication.DATASET
            tokenizer_dir.mkdir(parents=True)
            replication.write_json(tokenizer_dir / "tokenizer.json", {})
            for name in ("tokenizer_config.json", "special_tokens_map.json"):
                replication.write_json(tokenizer_dir / name, {"pad_token": "<pad>"})
            logs = experiment / "logging"
            logs.mkdir()
            (logs / "exp_cfg.yaml").write_text(
                f"dataset: {replication.DATASET}\nn_epochs: 1\n"
                "words_per_epoch: 100000000\ndatapoint_length: 16\nseed: 42\n"
                "batch_size: 2\nlearning_rate: 0.001\nweight_decay: 0\n"
                "warmup_ratio: 0.01\ngradient_clip_norm: 1\n",
                encoding="utf-8",
            )
            replication.write_json(run / "config.json", {"data": {"revision": "saved-pin"}})
            torch.save({"loss": 3.0}, logs / "epoch_0_metrics.pth")

            replication.export_checkpoint(run, output_dir=output)

            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["data"]["revision"], "saved-pin")
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"best_model", "config.json", "metrics.jsonl", "summary.json"},
            )
            self.assertEqual(
                {path.name for path in (output / "best_model").iterdir()},
                {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"},
            )
            self.assertTrue(source_checkpoint.is_file())

    def test_official_pretraining_requires_cuda_bfloat16(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_bf16_supported", return_value=False),
            self.assertRaisesRegex(RuntimeError, "bfloat16 support"),
        ):
            replication.require_bf16_cuda()

    def test_incomplete_cached_corpus_cannot_start_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout = root / "baseline" / "strict-gpt2"
            checkout.mkdir(parents=True)
            for name in (
                "config.yaml",
                "clean_dataset.py",
                "train_tokenizer.py",
                "training.py",
            ):
                (checkout / name).touch()
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "bnc_spoken.train.txt").touch()
            args = SimpleNamespace(
                checkout=checkout.parent,
                output_dir=root / "run",
                data_revision="pinned",
                seed=42,
            )
            with (
                patch.object(replication, "snapshot_download", return_value=snapshot),
                patch.object(replication, "require_bf16_cuda"),
                patch.object(replication, "run_python") as run,
                self.assertRaisesRegex(FileNotFoundError, "childes.train.txt"),
            ):
                replication.pretrain(args)
            run.assert_not_called()
            self.assertFalse(args.output_dir.exists())

    def test_qqp_reports_f1_on_the_published_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout = root / "evaluation"
            script = checkout / "strict" / "evaluation_pipeline" / "finetune" / "run.py"
            script.parent.mkdir(parents=True)
            script.touch()
            snapshot = root / "snapshot"
            data = snapshot / replication.QQP_DIR
            data.mkdir(parents=True)
            for name in ("qqp.train.jsonl", "qqp.valid.jsonl"):
                (data / name).touch()
            args = SimpleNamespace(
                checkout=checkout,
                output_dir=root / "scores",
                model="org/model",
                data_revision="pinned",
            )

            def run_qqp(directory, *command):
                self.assertEqual(directory, (checkout / "strict").resolve())
                self.assertEqual(
                    command[:2], ("-m", "evaluation_pipeline.finetune.run")
                )
                upstream = Path(command[command.index("--results_dir") + 1])
                result_dir = upstream / "model" / "main" / "finetune" / "qqp"
                result_dir.mkdir(parents=True)
                (result_dir / "results.txt").write_text(
                    "accuracy: 0.7\nf1: 0.625\n", encoding="utf-8"
                )
                (result_dir / "predictions.json").write_text(
                    '{"qqp":{"predictions":[]}}', encoding="utf-8"
                )
                save_dir = Path(command[command.index("--save_dir") + 1])
                checkpoint_dir = save_dir / "model" / "qqp"
                checkpoint_dir.mkdir(parents=True)
                (checkpoint_dir / "model.pt").write_bytes(b"original checkpoint")
                (checkpoint_dir / "epoch_1.pt").write_bytes(b"intermediate checkpoint")

            with (
                patch.object(replication, "snapshot_download", return_value=snapshot),
                patch.object(replication, "run_python", side_effect=run_qqp),
                patch("builtins.print") as output,
            ):
                replication.qqp(args)
            self.assertIn("QQP F1 62.50 (published 61.67)", output.call_args.args[0])
            self.assertEqual(
                sorted(path.name for path in args.output_dir.iterdir()),
                ["best.pt", "config.json", "predictions.json", "results.txt", "summary.json"],
            )
            self.assertEqual((args.output_dir / "best.pt").read_bytes(), b"original checkpoint")


if __name__ == "__main__":
    unittest.main()
