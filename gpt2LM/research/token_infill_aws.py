"""Stage and supervise the conditional valid-token-infill runs on SageMaker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = Path("dfm/research/valid_token_mask_sweep.json")
DFM_WEIGHTS = Path("dfm/results/best_model/model.safetensors")
SEEDS = (11, 22, 33)
WIDTHS = (256, 320, 384, 512)
MIXES = (30, 50, 70)
GPU_TYPES = (
    "ml.g6e.xlarge", "ml.g6e.2xlarge", "ml.g6e.4xlarge", "ml.g5.xlarge", "ml.g5.2xlarge",
    "ml.g5.4xlarge", "ml.g6.xlarge", "ml.g6.2xlarge", "ml.g6.4xlarge",
)
ACTIVE = {"InProgress", "Stopping"}
MODULE = "gpt2LM.research.token_infill_aws"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_recipe(width):
    return Path(f"gpt2LM/results_v2/width{width}/real/seed11/pretrain/config.json")


def stage(output):
    calibration = read_json(ROOT / CALIBRATION)
    if calibration["selected"]["dfm_masked_ppl_ratio"] >= calibration["dfm_masked_ppl_ratio_cap"]:
        raise ValueError("The selected setting does not satisfy the perplexity cap.")
    sources = [CALIBRATION, Path("gpt2LM/research/token_infill_aws.py"), Path("dfm/results/config.json"),
               Path("dfm/results/best_model/config.json"), DFM_WEIGHTS]
    for width in WIDTHS:
        sources.extend((baseline_recipe(width), Path(f"gpt2LM/configs/model{width}.json")))
    for directory, glob in (("dfm", "*.py"), ("gpt2LM", "*.py"), ("tokenizer", "*.json")):
        sources.extend(path.relative_to(ROOT) for path in (ROOT / directory).glob(glob))
    if sha256(ROOT / DFM_WEIGHTS) != calibration["checkpoint_sha256"]:
        raise ValueError("DFM checkpoint differs from the calibration checkpoint.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", compresslevel=1) as archive:
        for source in sorted(sources):
            archive.add(ROOT / source, arcname=source.as_posix())
    print(f"{sha256(output)}  {output}", flush=True)


def next_rate(rate):
    increased = Decimal(rate) * Decimal("1.4")
    rounded = increased.quantize(Decimal(1).scaleb(increased.adjusted() - 1), rounding=ROUND_HALF_UP)
    return format(rounded.normalize(), "f")


def train_key(seed, width, mix, rate):
    return f"w{width}-s{seed}-p{mix}-lr{int(Decimal(rate) * 1_000_000)}"


def requested_runs(results, starting_rates):
    runs = {f"pool-s{seed}": ("pool", seed) for seed in SEEDS}
    selections = {}
    if "pool-s11" not in results:
        return runs, selections
    for mix, width in ((mix, width) for mix in MIXES for width in WIDTHS):
        candidate, best = starting_rates[width], None
        while True:
            key = train_key(11, width, mix, candidate)
            runs[key] = ("train", 11, width, mix, candidate)
            if key not in results:
                break
            loss = results[key]["real_dev_loss"]
            if best is not None and loss >= best[1]:
                winner, _ = best
                selections[f"w{width}-p{mix}"] = {
                    "rate": winner, "seed11_run": train_key(11, width, mix, winner), "stopped_at": key,
                }
                for seed in SEEDS[1:]:
                    if f"pool-s{seed}" in results:
                        runs[train_key(seed, width, mix, winner)] = ("train", seed, width, mix, winner)
                break
            best = candidate, loss
            candidate = next_rate(candidate)
    return runs, selections


def worker(kind, seed, width=None, mix=None, rate=None):
    import torch
    from dfm import token_pool_sampling
    from gpt2LM.mixed_data import dfm_pool_sampling

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The pretraining recipes require a bf16-capable CUDA GPU.")
    mask_rate = read_json(ROOT / CALIBRATION)["selected"]["requested_mask_rate"]
    expected = token_pool_sampling(seed, mask_rate)
    model_dir = Path("/opt/ml/model")
    receipt = {"kind": kind, "seed": seed, "gpu": torch.cuda.get_device_name(0), "sampling": expected}
    if kind == "pool":
        pool = model_dir / "pool" / "dfm_train.npy"
        subprocess.run([sys.executable, "-u", "-m", "dfm", "generate", "--require-cuda", "--seed", str(seed),
                        "--token-mask-rate", str(mask_rate), "--batch-size", "64", "--log-every", "50",
                        "--output-dir", str(pool.parent)], check=True, cwd=ROOT)
        if dfm_pool_sampling(pool) != expected:
            raise RuntimeError("Generated pool provenance differs from the calibration settings.")
        receipt.update(read_json(pool.with_name("summary.json")), pool_sha256=sha256(pool))
    else:
        pool = ROOT / "pool" / "dfm_train.npy"
        pool.parent.mkdir()
        with tarfile.open("/opt/ml/input/data/pool/model.tar.gz") as archive:
            members = {member.name.removeprefix("./"): member for member in archive.getmembers()}
            for name in ("pool/dfm_train.npy", "pool/config.json", "pool/summary.json", "receipt.json"):
                member = members[name]
                if not member.isfile():
                    raise ValueError(f"Invalid pool artifact entry {name}")
                with archive.extractfile(member) as source, (ROOT / name).open("wb") as destination:
                    shutil.copyfileobj(source, destination)
        pool_receipt = read_json(ROOT / "receipt.json")
        if pool_receipt["pool_sha256"] != sha256(pool) or dfm_pool_sampling(pool) != expected:
            raise RuntimeError("Training pool digest or sampler provenance differs from the generated pool.")
        run = model_dir / "pretrain"
        floor = str(Decimal(rate) / 10)
        subprocess.run([sys.executable, "-u", "-m", "gpt2LM.train", "--width", str(width), "--seed", str(seed),
                        "--synthetic", str(pool), "--synthetic-percent", str(mix), "--learning-rate", rate,
                        "--min-learning-rate", floor, "--output-dir", str(run)], check=True, cwd=ROOT)
        config = read_json(run / "config.json")
        summary = read_json(run / "summary.json")
        epochs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        best = min(epochs, key=lambda row: row["real_dev_loss"])
        if (config["model"]["n_embd"] != width or config["data"]["synthetic_sampling"] != expected
                or config["data"]["synthetic_percent"] != mix
                or config["training"]["learning_rate"] != float(rate)
                or summary["real_dev_loss"] != best["real_dev_loss"] or summary["selected_epoch"] != best["epoch"]
                or summary["max_optimizer_updates"] != 18_960 or summary["max_prediction_targets"] != 308_023_260
                or not (run / "best_model/model.safetensors").is_file()):
            raise RuntimeError(f"Pretraining export differs from the width-{width} recipe or best epoch.")
        receipt.update(summary, width=width, mix=mix, rate=rate, pool_sha256=pool_receipt["pool_sha256"])
        shutil.copyfile(run / "metrics.jsonl", Path("/opt/ml/checkpoints/metrics.jsonl"))
        shutil.copyfile(run / "config.json", Path("/opt/ml/checkpoints/config.json"))
    write_json(model_dir / "receipt.json", receipt)
    write_json(Path("/opt/ml/checkpoints/receipt.json"), receipt)
    print("VERIFIED", json.dumps(receipt), flush=True)


def s3_parts(uri):
    location = urlparse(uri)
    if location.scheme != "s3" or not location.netloc:
        raise ValueError("Expected an S3 URI")
    return location.netloc, location.path.lstrip("/")


def training_request(profile, name, instance, uri, digest, run, pool_uri=None):
    result = f"{profile['result_prefix'].rstrip('/')}/token-infill/{name}"
    commands = (
        "set -euo pipefail",
        "mkdir -p /opt/ml/code/token-infill /opt/ml/checkpoints",
        "cd /opt/ml/code/token-infill",
        "bundle=/opt/ml/input/data/bundle/bundle.tar.gz",
        f'echo "{digest}  $bundle" | sha256sum -c -',
        'tar -xzf "$bundle"',
        "export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1",
        "python -m pip install --disable-pip-version-check 'transformers==4.57.3' 'datasets==4.0.0'",
        f"exec python -u -m {MODULE} worker {' '.join(map(str, run))}",
    )

    def channel(label, location):
        return {"ChannelName": label, "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": location, "S3DataDistributionType": "FullyReplicated",
        }}}

    return {
        "TrainingJobName": name, "RoleArn": profile["role_arn"],
        "AlgorithmSpecification": {"TrainingImage": profile["training_image"], "TrainingInputMode": "File",
                                   "ContainerEntrypoint": ["/bin/bash", "-c"],
                                   "ContainerArguments": ['exec /bin/bash -c "$*"', "worker",
                                                          *(line + ";" for line in commands)]},
        "InputDataConfig": [channel("bundle", uri)] + ([channel("pool", pool_uri)] if pool_uri else []),
        "OutputDataConfig": {"S3OutputPath": f"{result}/model/"},
        "CheckpointConfig": {"S3Uri": f"{result}/metrics/", "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 30},
        "StoppingCondition": {"MaxRuntimeInSeconds": 2 * 60 * 60},
        "EnableManagedSpotTraining": False,
    }


def supervise(bundle, state_path, once, *, profile=None):
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    if profile is None:
        profile = read_json(Path.home() / "sagemaker-synthetic-text-diffusion.json")
    if profile["region"] != "us-east-2" or profile["job_prefix"] != "synthetic-text-diffusion-":
        raise ValueError("Expected the Ohio SageMaker project profile.")
    digest = sha256(bundle)
    with tarfile.open(bundle) as archive:
        starting_rates = {width: str(json.load(archive.extractfile(baseline_recipe(width).as_posix()))
                                     ["training"]["learning_rate"]) for width in WIDTHS}
    aws = boto3.Session(region_name=profile["region"])
    config = Config(retries={"mode": "standard", "total_max_attempts": 8})
    sm, s3 = (aws.client(service, config=config) for service in ("sagemaker", "s3"))
    namespace = f"{profile['input_prefix'].rstrip('/')}/token-infill/{digest}"
    input_uri = f"{namespace}/bundle/bundle.tar.gz"
    bucket, object_key = s3_parts(input_uri)
    state = read_json(state_path) if state_path.exists() else {"digest": digest, "jobs": {}, "results": {}}
    if state["digest"] != digest:
        raise ValueError("The bundle changed. Use the original bundle for this sweep state.")
    try:
        head = s3.head_object(Bucket=bucket, Key=object_key)
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] not in (403, 404):
            raise
        s3.upload_file(str(bundle), bucket, object_key, ExtraArgs={"Metadata": {"sha256": digest}})
        head = s3.head_object(Bucket=bucket, Key=object_key)
    if head["Metadata"].get("sha256") != digest or head["ContentLength"] != bundle.stat().st_size:
        raise RuntimeError("The S3 bundle did not match the local archive.")

    jobs, results = state["jobs"], state["results"]
    last_statuses = None

    def describe(name):
        return sm.describe_training_job(TrainingJobName=name)

    def submit(item, instance):
        key, run = item
        name = f"{profile['job_prefix']}ti-{key}-{digest[:8]}"
        pool_uri = results[f"pool-s{run[1]}"]["staged_artifact"] if run[0] == "train" else None
        try:
            describe(name)
        except ClientError as exc:
            err = exc.response["Error"]
            if err["Code"] != "ValidationException" or not any(
                    text in err["Message"].lower() for text in ("not find", "not found", "does not exist")):
                raise
            try:
                sm.create_training_job(**training_request(profile, name, instance, input_uri, digest, run, pool_uri))
            except ClientError as submit_error:
                if submit_error.response["Error"]["Code"] not in ("ResourceLimitExceeded", "InsufficientCapacityError"):
                    raise
                print("CAPACITY", instance, key, submit_error.response["Error"]["Message"], flush=True)
                return key, None
        print("SUBMITTED", key, name, instance, flush=True)
        return key, name

    with ThreadPoolExecutor(max_workers=len(GPU_TYPES)) as executor:
        while True:
            descriptions = dict(zip(jobs, executor.map(describe, jobs.values())))
            statuses = {key: job["SecondaryStatus"] for key, job in descriptions.items()}
            if statuses != last_statuses:
                print("STATUS", json.dumps(statuses, sort_keys=True), flush=True)
                last_statuses = statuses
            for key, job in descriptions.items():
                status = job["TrainingJobStatus"]
                if key in results or status in ACTIVE:
                    continue
                if status != "Completed":
                    raise RuntimeError(f"{job['TrainingJobName']} {status}: {job.get('FailureReason', '')}")
                receipt_uri = job["CheckpointConfig"]["S3Uri"] + "receipt.json"
                receipt_bucket, receipt_key = s3_parts(receipt_uri)
                artifact = job["ModelArtifacts"]["S3ModelArtifacts"]
                try:
                    receipt = json.load(s3.get_object(Bucket=receipt_bucket, Key=receipt_key)["Body"])
                except ClientError as exc:
                    if exc.response["ResponseMetadata"]["HTTPStatusCode"] not in (403, 404):
                        raise
                    artifact_bucket, artifact_key = s3_parts(artifact)
                    with tempfile.TemporaryFile() as contents:
                        s3.download_fileobj(artifact_bucket, artifact_key, contents)
                        contents.seek(0)
                        with tarfile.open(fileobj=contents) as archive:
                            member = next(member for member in archive if member.name.removeprefix("./") == "receipt.json")
                            receipt = json.load(archive.extractfile(member))
                if receipt["kind"] == "pool":
                    expected_key = f"pool-s{receipt['seed']}"
                    staged = f"{namespace}/pool-s{receipt['seed']}/model.tar.gz"
                    source_bucket, source_key = s3_parts(artifact)
                    copy_bucket, copy_key = s3_parts(staged)
                    s3.copy_object(Bucket=copy_bucket, Key=copy_key, CopySource={"Bucket": source_bucket, "Key": source_key})
                    receipt["staged_artifact"] = staged
                else:
                    expected_key = train_key(receipt["seed"], receipt["width"], receipt["mix"], receipt["rate"])
                    if not math.isfinite(receipt["real_dev_loss"]):
                        raise RuntimeError(f"Nonfinite development loss for {key}")
                if expected_key != key:
                    raise RuntimeError(f"Unexpected receipt for {key}")
                results[key] = {**receipt, "artifact": artifact, "job": job["TrainingJobName"],
                                "billable_seconds": job.get("BillableTimeInSeconds")}
                print("RESULT", key, json.dumps(results[key]), flush=True)
                write_json(state_path, state)

            runs, selections = requested_runs(results, starting_rates)
            state["selections"] = selections
            write_json(state_path, state)
            if len(selections) == len(WIDTHS) * len(MIXES) and all(key in results for key in runs):
                print("FINISHED", json.dumps(selections), flush=True)
                return True
            pending = [(key, run) for key, run in runs.items() if key not in jobs]
            if pending:
                active_jobs = {job["TrainingJobName"] for job in descriptions.values() if job["TrainingJobStatus"] in ACTIVE}
                for status in ACTIVE:
                    for page in sm.get_paginator("list_training_jobs").paginate(StatusEquals=status):
                        active_jobs.update(job["TrainingJobName"] for job in page["TrainingJobSummaries"])
                busy = {job["ResourceConfig"]["InstanceType"] for job in executor.map(describe, sorted(active_jobs))
                        if job["TrainingJobStatus"] in ACTIVE}
                slots = [gpu for gpu in GPU_TYPES if gpu not in busy]
                while slots and pending:
                    batch_count = min(len(slots), len(pending))
                    batch, pending = pending[:batch_count], pending[batch_count:]
                    batch_slots, slots = slots[:batch_count], slots[batch_count:]
                    retry = []
                    for item, (key, name) in zip(batch, executor.map(submit, batch, batch_slots), strict=True):
                        if name:
                            jobs[key] = name
                            write_json(state_path, state)
                        else:
                            retry.append(item)
                    pending = retry + pending
            if once:
                return False
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage_args = commands.add_parser("stage")
    stage_args.add_argument("bundle", type=Path)
    launch_args = commands.add_parser("launch")
    launch_args.add_argument("bundle", type=Path)
    launch_args.add_argument("state", type=Path)
    launch_args.add_argument("--once", action="store_true")
    worker_args = commands.add_parser("worker")
    worker_args.add_argument("kind", choices=("pool", "train"))
    worker_args.add_argument("seed", type=int, choices=SEEDS)
    worker_args.add_argument("width", type=int, choices=WIDTHS, nargs="?")
    worker_args.add_argument("mix", type=int, choices=MIXES, nargs="?")
    worker_args.add_argument("rate", nargs="?")
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.bundle)
    elif args.command == "launch":
        supervise(args.bundle, args.state, args.once)
    else:
        worker(args.kind, args.seed, args.width, args.mix, args.rate)
