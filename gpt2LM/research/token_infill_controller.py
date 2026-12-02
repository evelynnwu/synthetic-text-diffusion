"""Run one reconciliation of the valid-token pretraining sweep from AWS Lambda."""

import json
import os
from pathlib import Path

import boto3
from botocore.config import Config

from .token_infill_aws import s3_parts, sha256, supervise


def handler(event, context):
    profile = json.loads(os.environ["SWEEP_PROFILE"])
    digest = os.environ["SWEEP_DIGEST"]
    prefix = f"{profile['input_prefix'].rstrip('/')}/token-infill/{digest}"
    bundle_bucket, bundle_key = s3_parts(f"{prefix}/bundle/bundle.tar.gz")
    state_bucket, state_key = s3_parts(f"{prefix}/controller/state.json")
    directory = Path("/tmp") / f"token-infill-{digest[:8]}"
    directory.mkdir(exist_ok=True)
    bundle = directory / "bundle.tar.gz"
    state = directory / "state.json"
    s3 = boto3.client("s3", region_name=profile["region"], config=Config(
        retries={"mode": "standard", "total_max_attempts": 8},
    ))
    if not bundle.is_file() or sha256(bundle) != digest:
        s3.download_file(bundle_bucket, bundle_key, str(bundle))
        if sha256(bundle) != digest:
            raise ValueError("Controller bundle does not match the verified digest.")
    s3.download_file(state_bucket, state_key, str(state))
    try:
        finished = supervise(bundle, state, once=True, profile=profile)
    finally:
        s3.upload_file(str(state), state_bucket, state_key)
    report = json.loads(state.read_text(encoding="utf-8"))
    return {"finished": finished, "jobs": len(report["jobs"]), "results": len(report["results"]),
            "selections": report.get("selections", {})}
