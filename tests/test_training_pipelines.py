import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from dfm import LEGACY_POOL_SAMPLER, baseline as dfm, standard_pool_sampling
import replicate_babylm as replication
from gpt2LM import lr_sweep, qqp
from gpt2LM import train as project_train
from gpt2LM.data import (
    DATASET,
    DATASET_REVISION,
    DEFAULT_TOKENIZER_PATH,
    DEFAULT_TOKENIZER_SHA256,
    REPO_ROOT,
    load_babylm_blocks,
    load_babylm_splits,
    load_tokenizer,
)
from gpt2LM.mixed_data import MixedSampler, prepare_mixed_data
from gpt2LM.model import has_model_export
from gpt2LM.optim import GradientClipper, learning_rate_factor
from gpt2LM.trainer import Trainer


class TrainingTests(unittest.TestCase):
    def test_sweep_distinguishes_completed_and_partial_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rate, complete in (("2e-3", True), ("3e-3", False)):
                run = root / f"width320_seed11_lr{rate}_cosine"
                run.mkdir()
                (run / "metrics.jsonl").write_text('{"epoch":1,"real_dev_loss":3.5}\n', encoding="utf-8")
                if complete:
                    (run / "summary.json").write_text("{}", encoding="utf-8")
            with patch("builtins.print") as print_line:
                lr_sweep.summarize(SimpleNamespace(output_root=root, width=320, seed=11))
        lines = [entry.args[0] for entry in print_line.call_args_list]
        self.assertEqual(lines[-2].split()[:2], ["0.002", "complete"])
        self.assertEqual(lines[-1].split()[:2], ["0.003", "incomplete"])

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
            patch("gpt2LM.data.load_dataset", return_value={"train": Dataset.from_dict({"text": lines})}) as download,
        ):
            splits = load_babylm_splits(chunk_lines=1)
            download.assert_called_once_with(DATASET, revision=DATASET_REVISION, keep_in_memory=False)
            download.return_value = {"train": Dataset.from_dict({"text": list(reversed(lines))})}
            with self.assertRaisesRegex(ValueError, "row order differs from pinned revision"):
                load_babylm_splits()
        self.assertEqual(
            sorted(line for lines in splits.values() for line in lines),
            lines,
        )

    def test_disk_backed_text_splits_and_packing_keep_token_order(self):
        raw_lines = [line for index in range(2200) for line in (" ", f"line {index}")]
        tokenizer = load_tokenizer()

        class ChunkedColumn:
            def __len__(self):
                return len(raw_lines)

            def __getitem__(self, key):
                self.assert_slice(key)
                return {"text": raw_lines[key]}

            @staticmethod
            def assert_slice(key):
                if key.start is None or key.stop is None or key.stop - key.start > 1024:
                    raise ValueError("The whole text column was read at once.")

        with patch("gpt2LM.data.load_dataset", return_value={"train": ChunkedColumn()}):
            train = load_babylm_splits(chunk_lines=400, dataset_name="fixture")["train"]
        kept = sorted(np.random.default_rng(0).permutation(6)[2:])
        expected_lines = [f"line {i}" for chunk in kept for i in range(chunk * 400, min((chunk + 1) * 400, 2200))]
        self.assertEqual(list(train), expected_lines)
        ids = tokenizer(expected_lines, add_special_tokens=False)["input_ids"]
        expected_tokens = [token for row in ids for token in (*row, tokenizer.eos_token_id)]
        with tempfile.TemporaryDirectory() as directory:
            blocks = load_babylm_blocks(tokenizer, train, 128, directory, "train")
            self.assertIsInstance(blocks, np.memmap)
            np.testing.assert_array_equal(blocks.reshape(-1), expected_tokens[:blocks.size])
            self.assertEqual(blocks.size, len(expected_tokens) // 128 * 128)
            del blocks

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

    def test_custom_tokenizer_directory_resolves_from_repository(self):
        tokenizer = load_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer.save_pretrained(root / "custom")
            with patch("gpt2LM.data.REPO_ROOT", root):
                restored = load_tokenizer("custom")
        self.assertEqual(restored.get_vocab(), tokenizer.get_vocab())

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
                (np.full((1, 128), 1, dtype=np.int32), "filled, unpadded"),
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
                trainer.save_checkpoint(best_checkpoint, 5, 1.4)
            self.assertFalse(best_checkpoint.with_suffix(".tmp").exists())
            checkpoint = torch.load(best_checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(set(checkpoint), {"model", "epoch", "val_loss"})
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(checkpoint["val_loss"], 1.0)
            self.assertEqual(list(root.rglob("*.pt")), [best_checkpoint])

    def test_random_replacement_changes_only_training_inputs(self):
        tokenizer = load_tokenizer()
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_embd=8, n_layer=1, n_head=1))
        config = {"data": {"random_replacement_rate": 0.15}, "training": {
            "seed": 11, "learning_rate": 0.001, "weight_decay": 0.0,
            "gradient_accumulation_steps": 1, "max_epochs": 1, "early_stopping_patience": 3,
        }}
        batch = torch.full((2, 64), 10)
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            trainer = Trainer(model, [], [], config, directory, tokenizer=tokenizer)
            with patch.object(model, "forward", wraps=model.forward) as forward:
                trainer._next_token_loss(batch)
                training_call = forward.call_args.kwargs
                model.eval()
                trainer._next_token_loss(batch)
                evaluation_call = forward.call_args.kwargs
        self.assertTrue(torch.equal(training_call["labels"], batch))
        changed = training_call["input_ids"][training_call["input_ids"].ne(batch)]
        self.assertGreater(changed.numel(), 0)
        self.assertTrue(set(changed.tolist()).isdisjoint(tokenizer.all_special_ids))
        self.assertTrue(torch.equal(evaluation_call["input_ids"], batch))

    def test_learning_rate_schedule_defaults_to_constant_and_decays_when_requested(self):
        constant = learning_rate_factor(0, 100, "constant", 1.0)
        self.assertEqual({constant(update) for update in range(100)}, {1.0})
        cosine = learning_rate_factor(10, 110, "cosine", 0.1)
        self.assertAlmostEqual(cosine(0), 0.1)
        self.assertAlmostEqual(cosine(9), 1.0)
        self.assertAlmostEqual(cosine(10), 1.0)
        self.assertAlmostEqual(cosine(60), 0.55)
        self.assertAlmostEqual(cosine(110), 0.1)
        self.assertAlmostEqual(cosine(500), 0.1)
        with self.assertRaises(ValueError):
            learning_rate_factor(0, 10, "linear", 1.0)

        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=8, n_layer=1, n_head=1, n_positions=16))
        batches = [torch.randint(3, 32, (2, 16)) for _ in range(4)]
        training = {"seed": 11, "learning_rate": 0.001, "weight_decay": 0.0, "gradient_accumulation_steps": 1,
                    "max_epochs": 1, "early_stopping_patience": 3}
        for extra, expected in (
            ({}, [0.001] * 4),
            ({"warmup_updates": 2, "lr_schedule": "cosine", "min_learning_rate": 0.0001, "max_grad_norm": 1.0},
             [0.0005, 0.001, 0.001, 0.00055]),
        ):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as directory, \
                    patch("torch.cuda.is_available", return_value=False):
                trainer = Trainer(model, batches, [], {"training": {**training, **extra}}, directory)
                rates, scheduler_step = [], trainer.scheduler.step

                def record_rate():
                    rates.append(trainer.optimizer.param_groups[0]["lr"])
                    scheduler_step()

                trainer.scheduler.step = record_rate
                trainer.train_one_epoch()
                if extra:
                    self.assertEqual(trainer.clipping_metrics["clip_total_updates"], 4)
                    self.assertEqual(trainer.clipping_metrics["post_warmup_updates"], 2)
                self.assertEqual(len(rates), len(expected))
                for rate, want in zip(rates, expected):
                    self.assertAlmostEqual(rate, want)

    def test_clipping_counts_warmup_and_post_warmup_updates(self):
        parameter = torch.nn.Parameter(torch.zeros(1))
        clipper = GradientClipper(3.0, parameter.device, warmup_remaining=1)
        for norm in (5.0, 4.0, 2.0):
            parameter.grad = torch.tensor([norm])
            self.assertAlmostEqual(clipper.step([parameter]).item(), norm)
            self.assertAlmostEqual(parameter.grad.item(), min(norm, 3.0), places=5)
        self.assertEqual(clipper.metrics(), {
            "clip_total_updates": 3,
            "clipped_updates": 2,
            "clip_fraction": 2 / 3,
            "post_warmup_updates": 2,
            "post_warmup_clipped_updates": 1,
            "post_warmup_clip_fraction": 0.5,
        })

    def test_bf16_training(self):
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=8, n_layer=1, n_head=1, n_positions=16))
        training = {"seed": 11, "learning_rate": 0.001, "weight_decay": 0.0, "gradient_accumulation_steps": 1,
                    "max_epochs": 1, "early_stopping_patience": 3, "bf16": True}
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            trainer = Trainer(model, [torch.randint(3, 32, (2, 16))], [], {"training": training}, directory)
            self.assertTrue(math.isfinite(trainer.train_one_epoch()))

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
            self.assertTrue(has_model_export(export))
            self.assertEqual(
                {path.name for path in export.iterdir()},
                {"config.json", "model.safetensors"},
            )
            run_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(run_config["data"]["tokenizer_path"], DEFAULT_TOKENIZER_PATH)
            self.assertEqual(run_config["training"]["optimizer"], "AdamW")
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["selected_epoch"], 1)
            reloaded_tokenizer = qqp.load_project_tokenizer(export)
            self.assertEqual(reloaded_tokenizer.get_vocab(), tokenizer.get_vocab())
            self.assertEqual(reloaded_tokenizer.special_tokens_map, tokenizer.special_tokens_map)
            (export / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n")
            self.assertFalse(has_model_export(export))

    def test_qqp_length_grouping_preserves_examples_and_reproducible_epochs(self):
        tokenizer = load_tokenizer()
        tokenizer.add_special_tokens({"sep_token": "[SEP]"})
        rows = [
            {"question1": f"Question {index}?", "question2": "word " * (1 + index * 37 % 80),
             "label": index % 2}
            for index in range(257)
        ]

        def contents(loader):
            examples, positions = [], 0
            for batch in loader:
                positions += batch["input_ids"].numel()
                for ids, mask, label in zip(batch["input_ids"], batch["attention_mask"], batch["labels"]):
                    tokens = tuple(ids[mask].tolist())
                    self.assertEqual(tokens[-1], tokenizer.eos_token_id)
                    self.assertEqual(tokens.count(tokenizer.sep_token_id), 1)
                    examples.append((tokens, label.item()))
            return examples, positions

        loader = qqp.pair_loader(rows, tokenizer, 128, 8, seed=0)
        repeat = qqp.pair_loader(rows, tokenizer, 128, 8, seed=0)
        expected = [(tuple(ids.tolist()), label) for ids, label in loader.dataset]
        first, grouped_positions = contents(loader)
        second, _ = contents(loader)
        self.assertCountEqual(first, expected)
        self.assertCountEqual(second, expected)
        self.assertEqual(first, contents(repeat)[0])
        self.assertEqual(second, contents(repeat)[0])
        self.assertNotEqual(first, second)
        self.assertEqual(len(loader), 33)

        random_loader = torch.utils.data.DataLoader(
            loader.dataset, batch_size=8, collate_fn=loader.collate_fn, shuffle=True,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertLess(grouped_positions, contents(random_loader)[1])
        evaluation = qqp.pair_loader(rows, tokenizer, 128, 8)
        self.assertEqual(contents(evaluation)[0], expected)

        # A dataset smaller than a batch must still keep every example.
        for count in (1, 3):
            with self.subTest(count=count):
                tiny = qqp.pair_loader(rows[:count], tokenizer, 128, 8, seed=0)
                self.assertCountEqual(contents(tiny)[0], expected[:count])
                self.assertEqual(len(tiny), 1)

    def test_project_qqp_selects_and_exports_a_classifier(self):
        tokenizer = load_tokenizer()
        rows = [
            {"question1": f"Shared question {group}?", "question2": f"Other {group} {label}? " * 40,
             "label": label, "id": f"pair-{group}-{label}"}
            for group in range(25) for label in (0, 1)
        ]
        train, dev = qqp.grouped_split(rows)
        self.assertTrue({row["question1"] for row in train}.isdisjoint(row["question1"] for row in dev))
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            root = Path(directory)
            model_dir = root / "detached_model"
            GPT2LMHeadModel(GPT2Config(
                vocab_size=len(tokenizer), n_embd=8, n_layer=1, n_head=1, n_positions=16,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )).save_pretrained(model_dir)
            train_path, test_path = root / "train.jsonl", root / "test.jsonl"
            train_path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            test_path.write_text("\n".join(map(json.dumps, rows[:4])), encoding="utf-8")
            output = root / "qqp"
            with patch.object(qqp, "download_qqp", return_value=(root, (train_path, test_path))):
                qqp.fine_tune(SimpleNamespace(
                    model=model_dir, output_dir=output, seed=42, batch_size=8, learning_rate=0.001, max_epochs=1,
                ))
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"best_model", "config.json", "metrics.jsonl", "predictions.json", "summary.json"},
            )
            self.assertEqual(
                {path.name for path in (output / "best_model").iterdir()},
                {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"},
            )
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["selected_epoch"], 1)
            self.assertEqual(sum(map(sum, summary["test"]["confusion_matrix"])), 4)
            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(config["training"]["group_by_length"])
            predictions = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual([row["id"] for row in predictions["qqp"]["predictions"]],
                             [row["id"] for row in rows[:4]])
            tuned_tokenizer = AutoTokenizer.from_pretrained(output / "best_model", local_files_only=True)
            batch = next(iter(qqp.pair_loader(rows[:2], tuned_tokenizer, 16, 2)))
            self.assertEqual(batch["input_ids"].shape, (2, 16))
            self.assertTrue((batch["input_ids"][:, -1] == tuned_tokenizer.eos_token_id).all())
            self.assertTrue(batch["input_ids"].eq(tuned_tokenizer.sep_token_id).sum(dim=1).eq(1).all())

    def test_notebook_qqp_reuses_only_complete_length_grouped_runs(self):
        notebook = json.loads((REPO_ROOT / "train_colab.ipynb").read_text(encoding="utf-8"))
        source = next(cell["source"] for cell in notebook["cells"] if cell.get("id") == "qqp-runs")
        for case in ("new", "current", "legacy", "disabled", "incomplete"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / "example"

                def write_results(*args):
                    output.mkdir(exist_ok=True)
                    (output / "summary.json").write_text(json.dumps({
                        "test": {"balanced_accuracy": 0.6, "f1": 0.5},
                    }), encoding="utf-8")

                if case != "new":
                    write_results()
                    training = {} if case == "legacy" else {"group_by_length": case != "disabled"}
                    (output / "config.json").write_text(json.dumps({"training": training}), encoding="utf-8")
                    (output / "predictions.json").write_text("{}", encoding="utf-8")
                namespace = {
                    "json": json, "qqp_dir": root,
                    "completed_runs": lambda: [("example", Path("pretrained"))],
                    "complete_run": lambda path: case != "incomplete",
                }
                with patch("builtins.print"):
                    # The notebook dispatches a subprocess; replace it to avoid real training.
                    dispatch = Mock(side_effect=write_results)
                    namespace["run_python"] = dispatch
                    if case in ("legacy", "disabled", "incomplete"):
                        with self.assertRaisesRegex(ValueError, "fresh directory"):
                            exec(source, namespace)
                        dispatch.assert_not_called()
                    else:
                        exec(source, namespace)
                        self.assertEqual(dispatch.call_count, int(case == "new"))

    def test_dfm_keeps_context_and_exports_compatible_training_blocks(self):
        tokenizer = load_tokenizer()
        model = dfm.DiscreteFlowModel(len(tokenizer), 128, width=8, layers=1, heads=2).eval()
        ids = tokenizer("A cat sits beside the window. [EOS] The rain soon passes.", add_special_tokens=False)["input_ids"]
        tokens = torch.tensor((ids * math.ceil(4 * 128 / len(ids)))[:4 * 128]).reshape(4, 128)
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loader = torch.utils.data.DataLoader(tokens, batch_size=2)
            loaders = {name: loader for name in ("train", "val", "test")}
            config = {
                "model": {"vocab_size": len(tokenizer), "seq_len": 128, "width": 8, "layers": 1, "heads": 2},
                "data": {
                    "seq_len": 128,
                    "dataset_revision": DATASET_REVISION,
                    "tokenizer_sha256": DEFAULT_TOKENIZER_SHA256["tokenizer.json"],
                },
                "training": {"seed": 42, "max_epochs": 1, "learning_rate": 0.001, "early_stopping_patience": 3},
            }
            model_dir = root / "model"
            dfm.train(model, loaders, tokenizer.mask_token_id, device, config, model_dir)
            self.assertEqual(
                {path.name for path in model_dir.iterdir()} - {".train.lock"},
                {"best_model", "config.json", "metrics.jsonl", "summary.json"},
            )
            self.assertTrue(has_model_export(model_dir / "best_model"))

            output = root / "pool"
            weights = model_dir / "best_model" / "model.safetensors"
            digest = hashlib.sha256(weights.read_bytes()).hexdigest()

            def prepare_fixture(_config, *, split_names):
                self.assertEqual(split_names, ("train",))
                return tokenizer, {"train": loader}

            with (
                patch.object(dfm, "prepare_data", new=prepare_fixture),
                patch("torch.cuda.is_available", return_value=False),
                patch("dfm.STANDARD_DFM_MODEL", model_dir.as_posix()),
                patch("dfm.STANDARD_DFM_SHA256", digest),
            ):
                dfm.main(["generate", "--output-dir", str(output), "--seed", "11"])
                resumed = root / "resumed"
                args = ["generate", "--output-dir", str(resumed), "--seed", "11"]
                dfm.main([*args, "--max-batches", "1"])
                self.assertTrue((root / "resumed.partial" / "checkpoint.pt").is_file())
                with self.assertRaisesRegex(ValueError, "different generation settings"):
                    dfm.main([*args, "--seed", "22"])
                dfm.main(args)
                self.assertFalse((root / "resumed.partial").exists())
            self.assertEqual({path.name for path in output.iterdir()}, {"config.json", "dfm_train.npy", "summary.json"})
            pool_config_path = output / "config.json"
            pool_config = json.loads(pool_config_path.read_text(encoding="utf-8"))
            expected = {"mask_rate": 0.32, "temperature": 1.0, "sampler": "sequential_boundary_conditioned",
                        "checkpoint_sha256": digest, "seed": 11}
            self.assertEqual({key: pool_config[key] for key in expected}, expected)
            blocks = np.load(output / "dfm_train.npy", allow_pickle=False)
            np.testing.assert_array_equal(blocks, np.load(resumed / "dfm_train.npy", allow_pickle=False))
            self.assertEqual(blocks.shape, (4, 128))
            self.assertEqual(blocks.dtype, np.int32)
            special = tokens.eq(tokenizer.eos_token_id)
            np.testing.assert_array_equal(blocks[special.numpy()], tokens[special].numpy())
            self.assertTrue(np.any(blocks != tokens.numpy()))

            mixed_config = {
                "data": {"seq_len": 128, "synthetic_path": output / "dfm_train.npy"},
                "training": {"seed": 22},
            }
            with patch("gpt2LM.mixed_data.prepare_data") as prepare, patch("dfm.STANDARD_DFM_SHA256", digest):
                with self.assertRaisesRegex(ValueError, "DFM pool seed 11 does not match LM training seed 22"):
                    prepare_mixed_data(mixed_config)
                prepare.assert_not_called()
                mixed_config["training"]["seed"] = 11
                old_config = {**pool_config, "mask_rate": 0.30, "steps": 16}
                old_config.pop("sampler")
                old_config.pop("checkpoint_sha256")
                pool_config_path.write_text(json.dumps(old_config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Regenerate this DFM pool"):
                    prepare_mixed_data(mixed_config)
                prepare.assert_not_called()
                pool_config_path.write_text(json.dumps(pool_config), encoding="utf-8")
                prepare.side_effect = lambda _config, *, tokenizer: (tokenizer, {"train": loader})
                _, mixed_loaders = prepare_mixed_data(mixed_config)
                self.assertEqual(expected, standard_pool_sampling(11))
                self.assertEqual(mixed_config["data"]["synthetic_sampling"], expected)
                del mixed_loaders
                legacy = {**pool_config, "sampler": LEGACY_POOL_SAMPLER}
                pool_config_path.write_text(json.dumps(legacy), encoding="utf-8")
                prepare_mixed_data(mixed_config)
                self.assertEqual(mixed_config["data"]["synthetic_sampling"]["sampler"], LEGACY_POOL_SAMPLER)

    def test_dfm_lr_sweep_pairs_variable_validation_across_trials(self):
        tokens = torch.arange(4 * 16).reshape(4, 16) % 29 + 3
        loader = torch.utils.data.DataLoader(tokens, batch_size=4)
        config = {
            "model": {"vocab_size": 32, "seq_len": 16, "width": 8, "layers": 1, "heads": 2},
            "training": {"seed": 42, "max_epochs": 2, "learning_rate": 0.001, "early_stopping_patience": 3},
        }
        passes = []
        reconstruction = dfm.reconstruction

        def record_mask(model, tokens, mask, time, mask_id):
            if not model.training:
                passes.append((time.clone(), mask.clone()))
            return reconstruction(model, tokens, mask, time, mask_id)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(dfm, "prepare_data", return_value=(
                SimpleNamespace(mask_token_id=1), {name: loader for name in ("train", "val", "test")},
            )),
            patch.object(dfm, "reconstruction", side_effect=record_mask),
        ):
            output = Path(directory) / "sweep"
            dfm.learning_rate_sweep(config, torch.device("cpu"), output, (0.0003, 0.0006))
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["validation_masking"], "uniform_time_per_epoch")
        self.assertEqual(summary["best"]["masked_dev_loss"], min(row["masked_dev_loss"] for row in summary["runs"]))
        self.assertEqual(len(passes), 6)
        self.assertGreater(len(passes[0][0].unique()), 1)
        self.assertFalse(torch.equal(passes[0][1], passes[1][1]))
        self.assertEqual(len(passes[2][0].unique()), 1)
        for first, second in zip(passes[:3], passes[3:]):
            self.assertTrue(torch.equal(first[0], second[0]))
            self.assertTrue(torch.equal(first[1], second[1]))

    def test_dfm_resumes_after_failed_checkpoint_write(self):
        device = torch.device("cpu")
        tokens = torch.arange(6 * 16).reshape(6, 16) % 29 + 3
        config = {
            "model": {"vocab_size": 32, "seq_len": 16, "width": 8, "layers": 1, "heads": 2},
            "training": {
                "seed": 42, "max_epochs": 3, "learning_rate": 0.001, "early_stopping_patience": 3,
                "lr_schedule": "cosine", "warmup_updates": 2, "min_lr_ratio": 0.1, "log_every_batches": 2,
                "max_grad_norm": 1.0,
            },
        }

        def train(output, *, resume=False):
            torch.manual_seed(42)
            model = dfm.DiscreteFlowModel(**config["model"])
            loaders = {
                name: torch.utils.data.DataLoader(
                    tokens, batch_size=2, shuffle=name == "train",
                    generator=torch.Generator().manual_seed(42),
                ) for name in ("train", "val", "test")
            }
            dfm.train(model, loaders, 1, device, config, output, resume=resume)

        save = torch.save

        def fail_on_epoch_two(checkpoint, file):
            if len(checkpoint["metrics"]) == 2:
                file.write(b"partial checkpoint")
                raise OSError("interrupted checkpoint write")
            save(checkpoint, file)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uninterrupted, interrupted = root / "full", root / "interrupted"
            train(uninterrupted)
            with (
                patch.object(dfm.torch, "save", side_effect=fail_on_epoch_two),
                self.assertRaisesRegex(OSError, "interrupted checkpoint write"),
            ):
                train(interrupted)
            checkpoint = torch.load(interrupted / "checkpoint.pt", map_location="cpu", weights_only=True)
            self.assertEqual([row["epoch"] for row in checkpoint["metrics"]], [1])
            self.assertEqual(checkpoint["scheduler"]["last_epoch"], 3)
            self.assertEqual(checkpoint["metrics"][0]["clip_total_updates"], 3)
            self.assertEqual(checkpoint["metrics"][0]["post_warmup_updates"], 1)
            self.assertFalse((interrupted / "checkpoint.pt.tmp").exists())
            (interrupted / "metrics.jsonl").write_text("incomplete log", encoding="utf-8")
            train(interrupted, resume=True)
            for name in ("metrics.jsonl", "summary.json", "best_model/model.safetensors"):
                self.assertEqual((interrupted / name).read_bytes(), (uninterrupted / name).read_bytes())
            self.assertFalse((interrupted / "checkpoint.pt").exists())
            with self.assertRaisesRegex(FileExistsError, "already complete"):
                train(interrupted, resume=True)

    def test_dfm_requires_cuda_before_preparing_data(self):
        with (
            patch("sys.argv", ["dfm", "train", "--require-cuda", "--output-dir", "unused"]),
            patch.object(dfm.torch.cuda, "is_available", return_value=False),
            patch.object(dfm, "prepare_data") as prepare,
            patch("sys.stderr") as stderr,
            self.assertRaises(SystemExit),
        ):
            dfm.main()
        prepare.assert_not_called()
        self.assertIn("CUDA is required", stderr.write.call_args.args[0])


class ReplicationTests(unittest.TestCase):
    def test_project_checkpoint_is_routed_to_project_qqp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "strict/evaluation_pipeline/finetune/run.py"
            script.parent.mkdir(parents=True)
            script.touch()
            model_dir = root / "best_model"
            GPT2Config(n_positions=128, bos_token_id=None, use_cache=False).save_pretrained(model_dir)
            args = SimpleNamespace(checkout=root, model=str(model_dir), output_dir=root / "qqp")
            with patch.object(replication, "download_qqp") as download:
                with self.assertRaisesRegex(ValueError, "gpt2LM.qqp"):
                    replication.qqp(args)
            download.assert_not_called()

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
