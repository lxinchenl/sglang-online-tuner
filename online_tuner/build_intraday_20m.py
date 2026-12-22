"""Build a 20-minute (1200s) high-contrast intraday diurnal replay for RTX 4090 (CG OFF).

Compresses a 24-hour serving cycle into 5 distinct, physically calibrated regimes:
  1. night_trough       (  0-180s, 00:00-06:00): light baseline (~2.1 RPS, low reuse)
  2. morning_rag_peak   (180-450s, 06:00-11:00): high-RPS RAG/template rush (~8.3 RPS, ~60% token prefix sharing)
  3. noon_bimodal_spike (450-720s, 11:00-15:00): 0% prefix sharing, bimodal short+monster bursts (~4.8 RPS)
  4. evening_agent_peak (720-990s, 15:00-21:00): second rush, multi-turn agent tool loops (~8.2 RPS, ~62% token prefix sharing)
  5. late_night_decay   (990-1200s, 21:00-24:00): smooth diurnal taper (~5.0 -> 1.8 RPS)
"""

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

SEED = 20261215
DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
ROOT = DATASETS_DIR / "intraday_20m_rtx4090_cg_off_cal"

PHASES = (
    ("night_trough", 0, 180),
    ("morning_rag_peak", 180, 450),
    ("noon_bimodal_spike", 450, 720),
    ("evening_agent_peak", 720, 990),
    ("late_night_decay", 990, 1200),
)


def _target_rps(name: str, local_t: float, span: float, profile: str = "cal") -> float:
    frac = max(0.0, min(1.0, local_t / span))
    if name == "night_trough":
        return 1.8 + 0.6 * frac
    if name == "morning_rag_peak":
        if profile == "v1":
            # Original near-saturation rush (~9.8 RPS / ~381 tok/s)
            base = 8.7 + 1.5 * math.sin(math.pi * frac)
            burst = 0.8 if (local_t % 45.0) < 10.0 else 0.0
            return base + burst
        # Calibrated morning rush (~9.0 RPS / ~351 tok/s, rho ~0.91, bursts ~390 tok/s)
        base = 8.0 + 1.3 * math.sin(math.pi * frac)
        burst = 0.7 if (local_t % 45.0) < 10.0 else 0.0
        return base + burst
    if name == "noon_bimodal_spike":
        if profile == "v1":
            return 7.2 if (local_t % 60.0) < 15.0 else 5.0
        # Calibrated bimodal base (4.8 RPS) with periodic 15s noon spikes (6.9 RPS)
        return 6.9 if (local_t % 60.0) < 15.0 else 4.8
    if name == "evening_agent_peak":
        if profile == "v1":
            # Original saturation rush (~9.8 RPS / ~390 tok/s)
            base = 8.6 + 1.5 * math.sin(math.pi * frac)
            burst = 0.8 if (local_t % 50.0) < 10.0 else 0.0
            return base + burst
        # Calibrated evening rush (~8.8 RPS / ~352 tok/s, rho ~0.91, bursts ~392 tok/s)
        base = 7.8 + 1.3 * math.sin(math.pi * frac)
        burst = 0.7 if (local_t % 50.0) < 10.0 else 0.0
        return base + burst
    # late_night_decay: smooth ramp down 4.8 -> 1.8
    return 4.8 - 3.0 * frac


def _prefix_length(ids):
    idx = 0
    while idx < len(ids) and ids[idx] < 50_000:
        idx += 1
    return idx


def make_trace(root: Path | None = None, profile: str = "cal"):
    if root is None:
        name_suffix = "" if profile == "v1" else f"_{profile}"
        root = DATASETS_DIR / f"intraday_20m_rtx4090_cg_off{name_suffix}"
    rng = random.Random(SEED)
    root.mkdir(parents=True, exist_ok=True)
    trace = root / "stream.jsonl"
    phase_summaries = []
    req_id = 0

    with trace.open("w", encoding="utf-8", newline="\n") as stream:
        for name, start, end in PHASES:
            span = end - start
            max_rate = 14.0
            t = float(start)
            in_lens, out_lens, pref_lens = [], [], []
            long_cnt = 0

            while True:
                t += rng.expovariate(max_rate)
                if t >= end:
                    break
                local_t = t - start
                rps = _target_rps(name, local_t, span, profile=profile)
                if rng.random() * max_rate >= rps:
                    continue

                is_long = False
                if name == "night_trough":
                    input_len = rng.randint(240, 520)
                    output_len = rng.randint(35, 75)
                    if rng.random() < 0.12:
                        fam = rng.randrange(4)
                        p_len = 160
                        prefix = list(range(1000 + fam * 256, 1000 + fam * 256 + p_len))
                    else:
                        prefix = []
                elif name == "morning_rag_peak":
                    # 14 Zipf RAG/template prefixes x 448 shared tokens (> KV pool with active seqs -> real eviction!)
                    input_len = rng.randint(580, 760)
                    output_len = rng.randint(32, 46)
                    if rng.random() < 0.88:
                        fam = rng.choices(range(14), weights=[22, 18, 14, 11, 8, 6, 5, 4, 3, 3, 2, 2, 1, 1])[0]
                        p_len = 448
                        prefix = list(range(5000 + fam * 512, 5000 + fam * 512 + p_len))
                    else:
                        prefix = []
                elif name == "noon_bimodal_spike":
                    # 0% prefix sharing; extreme bimodal short vs monster long-context mix
                    is_long = rng.random() < 0.27
                    if is_long:
                        input_len = rng.randint(860, 1200)
                        output_len = rng.randint(150, 210)
                    else:
                        input_len = rng.randint(120, 240)
                        output_len = rng.randint(18, 36)
                    prefix = []
                elif name == "evening_agent_peak":
                    # 16 Zipf multi-turn agent/tool prefixes x 480 shared tokens (> KV pool -> real eviction!)
                    input_len = rng.randint(620, 820)
                    output_len = rng.randint(32, 48)
                    if rng.random() < 0.88:
                        fam = rng.choices(range(16), weights=[20, 16, 13, 10, 8, 6, 5, 4, 3, 3, 3, 2, 2, 2, 2, 1])[0]
                        p_len = 480
                        prefix = list(range(15000 + fam * 512, 15000 + fam * 512 + p_len))
                    else:
                        prefix = []
                else:
                    # late_night_decay
                    frac = local_t / span
                    input_len = rng.randint(260, 540)
                    output_len = rng.randint(35, 75)
                    if rng.random() < (0.28 - 0.22 * frac):
                        fam = rng.randrange(4)
                        p_len = 192
                        prefix = list(range(25000 + fam * 512, 25000 + fam * 512 + p_len))
                    else:
                        prefix = []

                assert input_len + output_len <= 1450, (name, input_len, output_len)
                suffix = rng.choices(range(50_000, 140_000), k=input_len - len(prefix))
                input_ids = prefix + suffix

                row = {
                    "rid": f"intraday20m-{name}-{req_id:05d}",
                    "timestamp": round(t * 1000.0, 6),
                    "input_ids": input_ids,
                    "max_new_tokens": output_len,
                    "output_length": output_len,
                }
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")

                in_lens.append(input_len)
                out_lens.append(output_len)
                pref_lens.append(len(prefix))
                long_cnt += int(is_long)
                req_id += 1

            phase_summaries.append({
                "name": name,
                "start_s": start,
                "end_s": end,
                "requests": len(in_lens),
                "rps": round(len(in_lens) / span, 3),
                "in_mean": round(statistics.mean(in_lens), 1),
                "in_cv": round(statistics.stdev(in_lens) / statistics.mean(in_lens), 3) if len(in_lens) > 1 else 0.0,
                "out_mean": round(statistics.mean(out_lens), 1),
                "out_cv": round(statistics.stdev(out_lens) / statistics.mean(out_lens), 3) if len(out_lens) > 1 else 0.0,
                "output_tps": round(sum(out_lens) / span, 2),
                "shared_prefix_pct": round(100.0 * sum(pref_lens) / sum(in_lens), 2),
                "long_requests": long_cnt,
            })

    sha = hashlib.sha256(trace.read_bytes()).hexdigest()
    manifest = {
        "name": root.name,
        "profile": profile,
        "seed": SEED,
        "cuda_graph": "off",
        "duration_seconds": PHASES[-1][2],
        "requests": req_id,
        "trace_sha256": sha,
        "phases": phase_summaries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("cal", "v1"), default="cal")
    args = ap.parse_args()
    print(json.dumps(make_trace(profile=args.profile), indent=2))
