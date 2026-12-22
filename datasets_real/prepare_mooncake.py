"""Prepare deterministic, duration-matched Mooncake FAST'25 replays."""

import argparse
import hashlib
import json
import math
import random
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

CONTEXT = 16384
BLOCK = 512
COMMIT = "a91955fbae25cdc41fbb768bd75700a100e917cf"

# Stages use fixed source start times and exact replay durations. The source
# end moves when the calibrated rate differs from 0.70.
PLANS = {
    "mooncake_toolagent_20m": (("toolagent", 1500, 1200),),
    "mooncake_conv_to_tool_20m": (("conversation", 600, 600), ("toolagent", 1920, 600)),
    "mooncake_conv_train_15m": (("conversation", 1200, 900),),
}


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return sorted(rows, key=lambda row: row["timestamp"])


def signature(row):
    return row["timestamp"], row["input_length"], row["output_length"], tuple(row["hash_ids"])


@lru_cache(maxsize=8192)
def tokens(namespace, block_id):
    rng = random.Random(f"mooncake-fast25-v1:{namespace}:{block_id}")
    return tuple(rng.randrange(1000, 50000) for _ in range(BLOCK))


def write_stage(file, rows, namespace, tag, source_start_s, duration_s, stage_start_s,
                rate_scale, exclude=None):
    start_ms = 1000 * source_start_s
    end_ms = Decimal(start_ms) + 1000 * duration_s * rate_scale
    written = excluded_context = excluded_overlap = 0
    for index, row in enumerate(rows):
        timestamp = row["timestamp"]
        if timestamp < start_ms:
            continue
        if timestamp >= end_ms:
            break
        in_len, out_len = row["input_length"], row["output_length"]
        if exclude is not None and signature(row) in exclude:
            excluded_overlap += 1
            continue
        if in_len + out_len > CONTEXT:
            excluded_context += 1
            continue
        blocks = row["hash_ids"]
        if len(blocks) != math.ceil(in_len / BLOCK) or out_len <= 0:
            raise ValueError(f"Invalid prompt blocks or output length in {namespace}:{index}")
        ids = [token for block_id in blocks for token in tokens(namespace, block_id)][:in_len]
        elapsed_ms = Decimal(timestamp - start_ms) / rate_scale
        record = dict(
            rid=f"{tag}-{namespace}-{index:05d}",
            timestamp=float(1000 * stage_start_s + elapsed_ms),
            input_ids=ids, input_length=in_len, output_length=out_len, max_new_tokens=out_len,
        )
        file.write(json.dumps(record, separators=(",", ":")) + "\n")
        written += 1
    return dict(
        trace=namespace, hash_namespace=namespace,
        start_s=stage_start_s, end_s=stage_start_s + duration_s,
        source_start_s=source_start_s, source_end_s=float(end_ms / 1000),
        requests=written, excluded_context=excluded_context, excluded_overlap=excluded_overlap,
    )


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(root, raw, rate):
    paths = {n: raw / f"{n}_trace.jsonl" for n in ("conversation", "toolagent")}
    rows = {n: read_rows(path) for n, path in paths.items()}
    tool_signatures = {signature(row) for row in rows["toolagent"]}
    overlap = {signature(row) for row in rows["conversation"]} & tool_signatures
    source = {n: {"filename": path.name, "sha256": sha256(path)}
              for n, path in paths.items()}
    if any((root / name).exists() for name in PLANS):
        raise FileExistsError("One or more destination datasets already exist")
    for name, plan in PLANS.items():
        dest = root / name
        dest.mkdir(parents=True, exist_ok=False)
        stream = dest / "stream.jsonl"
        stages = []
        elapsed = 0
        with stream.open("x", encoding="utf-8", newline="\n") as file:
            for namespace, start, duration in plan:
                stages.append(write_stage(file, rows[namespace], namespace, name, start, duration,
                                          elapsed, rate, overlap if name.endswith("_train_15m") else None))
                elapsed += duration
        manifest = dict(
            name=name, duration_seconds=elapsed,
            requests=sum(stage["requests"] for stage in stages),
            rate_scale=float(rate), context_length=CONTEXT, hash_block_tokens=BLOCK,
            token_mapping='random.Random("mooncake-fast25-v1:{namespace}:{block_id}").randrange(1000,50000)',
            mooncake_commit=COMMIT, sources=source,
            train_exclusion_conflicting_signatures=len(overlap) if name.endswith("_train_15m") else 0,
            stream_sha256=sha256(stream), stages=stages,
        )
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest), flush=True)


if __name__ == "__main__" and __file__ != "<stdin>":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate-scale", required=True, type=Decimal, choices=(Decimal(".65"), Decimal(".70"), Decimal(".75")))
    raw = Path(__file__).resolve().parents[2] / "final" / "datasets_real" / "mooncake_raw"
    parser.add_argument("--raw", type=Path, default=raw)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    options = parser.parse_args()
    build(options.out, options.raw, options.rate_scale)
