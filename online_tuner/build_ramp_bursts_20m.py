"""Build a 20-minute synthetic ramp, burst, and taper replay."""

import hashlib
import json
import random
from pathlib import Path


SEED = 20261211
PHASES = (
    ("ramp_up", 0, 300, 1.6, 2.6, 0.20, 0.35, 0.65),
    ("ramp_long", 300, 600, 2.6, 3.6, 0.35, 0.65, 0.30),
    ("bursts", 600, 900, 2.65, 2.65, 0.40, 0.40, 0.50),
    ("taper", 900, 1200, 2.7, 1.7, 0.50, 0.23, 0.65),
)
ROOT = Path(__file__).resolve().parent / "datasets" / "ramp_bursts_20m"


def make_trace():
    rng = random.Random(SEED)
    ROOT.mkdir(parents=True, exist_ok=True)
    trace = ROOT / "stream.jsonl"
    phases = []
    request_id = 0
    with trace.open("w", encoding="utf-8", newline="\n") as stream:
        for name, start, end, rps0, rps1, long0, long1, reuse_probability in PHASES:
            t = start
            input_total = output_total = long_count = reused_count = 0
            first_id = request_id
            while True:
                t += rng.expovariate(5.2)
                if t >= end:
                    break
                fraction = (t - start) / (end - start)
                target_rps = rps0 + fraction * (rps1 - rps0)
                if name == "bursts" and (t - start) % 60 < 12:
                    target_rps = 5.2
                if rng.random() * 5.2 >= target_rps:
                    continue
                long = rng.random() < long0 + fraction * (long1 - long0)
                input_len = rng.randint(672, 1024) if long else rng.randint(176, 408)
                output_len = rng.randint(72, 128) if long else rng.randint(24, 64)
                shared = rng.random() < reuse_probability
                if shared:
                    cohort = int(t // 120)
                    if cohort and rng.random() > min(1.0, (t % 120) / 35):
                        cohort -= 1
                    family = cohort * 4 + rng.randrange(4)
                    prefix_start = 9000 + family * 256
                    input_ids = list(range(prefix_start, prefix_start + (256 if long else 128)))
                else:
                    input_ids = []
                input_ids += rng.choices(range(50_000, 140_000), k=input_len - len(input_ids))
                row = {
                    "rid": f"ramp20m-{name}-{request_id:05}",
                    "timestamp": round(t * 1000, 6),
                    "input_ids": input_ids,
                    "max_new_tokens": output_len,
                    "output_length": output_len,
                }
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                input_total += input_len
                output_total += output_len
                long_count += long
                reused_count += shared
                request_id += 1
            phases.append({
                "phase": name, "start_s": start, "end_s": end,
                "requests": request_id - first_id, "input_tokens": input_total,
                "output_tokens": output_total, "long_requests": long_count,
                "requests_with_shared_prefix": reused_count,
            })
    manifest = {
        "seed": SEED, "duration_seconds": PHASES[-1][2], "requests": request_id,
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(), "phases": phases,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(make_trace(), indent=2))
