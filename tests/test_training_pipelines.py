import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from transformers import GPT2Config, GPT2LMHeadModel

import replicate_babylm as replication
from gpt2LM.mixed_data import MixedSampler, prepare_mixed_data
from gpt2LM.trainer import Trainer


class TrainingTests(unittest.TestCase):
    def test_mixed_sampler_matches_real_epoch_size_and_is_reproducible(self):
        sampler = MixedSampler(num_real=20, num_synthetic=4, seed=22)
        repeat = MixedSampler(num_real=20, num_synthetic=4, seed=22)
        for _ in range(2):
            indices = list(sampler)
            self.assertEqual(indices, list(repeat))
            self.assertEqual(len(indices), 20)
            real = [index for index in indices if index < 20]
            synthetic = [index for index in indices if index >= 20]
            self.assertEqual(len(set(real)), 14)
            self.assertEqual(len(synthetic), 6)
            self.assertEqual(set(synthetic), {20, 21, 22, 23})
        with self.assertRaises(ValueError):
            MixedSampler(num_real=20, num_synthetic=0, seed=22)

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
            output = Path(directory)
            trainer = Trainer(model, [], [], config, output)
            with (
                patch.object(trainer, "train_one_epoch", return_value=1.0),
                patch.object(
                    trainer, "evaluate", side_effect=[1.1, 1.0, 1.1, 1.2, 1.3]
                ),
            ):
                trainer.fit()

            def interrupted_save(_checkpoint, temporary_path):
                temporary_path.write_bytes(b"partial checkpoint")
                raise OSError("interrupted write")

            with (
                patch("gpt2LM.trainer.torch.save", side_effect=interrupted_save),
                self.assertRaisesRegex(OSError, "interrupted write"),
            ):
                trainer.save_checkpoint("best.pt", 5, 1.0, 1.4)
            self.assertFalse((output / "best.tmp").exists())
            trainer.load_checkpoint(output / "best.pt")
            self.assertEqual(trainer.start_epoch, 2)
            self.assertEqual(trainer.best_val_loss, 1.0)
            self.assertTrue((output / "checkpoint_epoch_5.pt").is_file())


class ReplicationTests(unittest.TestCase):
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
                result_dir = args.output_dir / "model" / "main" / "finetune" / "qqp"
                result_dir.mkdir(parents=True)
                (result_dir / "results.txt").write_text(
                    "accuracy: 0.7\nf1: 0.625\n", encoding="utf-8"
                )

            with (
                patch.object(replication, "snapshot_download", return_value=snapshot),
                patch.object(replication, "run_python", side_effect=run_qqp),
                patch("builtins.print") as output,
            ):
                replication.qqp(args)
            self.assertIn("QQP F1 62.50 (published 61.67)", output.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
