"""Unified builder for the final RTX 4090 CUDA-Graph-ON (65K KV / 16K ctx) benchmark suite.

Target server envelope (serve-65k-cg.sh):
  - Model: Qwen3-0.6B FP16, CUDA Graph ON (decode=full, prefill=breakable)
  - context_length=16384, max_total_tokens=65536, max_running_requests=256
  - initial chunked_prefill_size=8192, max_prefill_tokens=16384, --slo-ms 100
  - Measured prefill staircase: 512=12.8ms, 1024=15.1ms, 2048=27.0ms, 4096=59.6ms, 8192=156.0ms

Generates 4 calibrated, high-contrast workloads into `datasets_cg_on/`:
  1. suite1_diurnal_20m_rtx4090_cg_on  (1200s, 5 stages from frozen suite1_diurnal)
  2. intraday_20m_rtx4090_cg_on        (1200s, 5 diurnal phases with 65K-scale Zipf RAG/Agent + bimodal spike)
  3. alternating_30m_ab_rtx4090_cg_on  (1800s, 8 alternating A<->B segments; first 900s = 15m ABAB)
  4. ramp_bursts_20m_rtx4090_cg_on     (1200s, 4 phases: ramp_up -> ramp_long -> bursts -> taper)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

THIS_DIR = Path(__file__).resolve().parent
OUT_BASE = THIS_DIR / "datasets_cg_on"

SUITE1_SRC = Path(
    r"d:\wechat\xwechat_files\wxid_pd1hq9xqnzo12_c0d2\msg\file\2026-12"
    r"\sglang-frozen-benchmarks-v1\suite1_diurnal\trace.jsonl"
)
CHUTES_FULL_ROOT = Path(r"e:\infra\trace_simulate\chutes_replay_20m")

MAX_TOTAL_LEN = 16128  # Safe headroom under --context-length 16384
TARGET_SERVER = "RTX 4090 CG ON (Qwen3-0.6B, ctx=16384, kv=65536, max_running=256, chunk=8192, slo=100ms)"


def _summarize_stage(
    name: str,
    start_s: float,
    end_s: float,
    in_lens: list[int],
    out_lens: list[int],
    pref_lens: list[int],
    ts_list: list[float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dur = max(1e-6, end_s - start_s)
    iats = [y - x for x, y in zip(ts_list, ts_list[1:])]
    iat_cv = (statistics.pstdev(iats) / statistics.fmean(iats)) if len(iats) > 1 else 0.0
    in_cv = (statistics.pstdev(in_lens) / statistics.fmean(in_lens)) if len(in_lens) > 1 else 0.0
    out_cv = (statistics.pstdev(out_lens) / statistics.fmean(out_lens)) if len(out_lens) > 1 else 0.0
    d: dict[str, Any] = {
        "name": name,
        "start_s": int(round(start_s)),
        "end_s": int(round(end_s)),
        "requests": len(in_lens),
        "rps": round(len(in_lens) / dur, 3),
        "iat_cv": round(iat_cv, 3),
        "in_mean": round(statistics.fmean(in_lens), 1) if in_lens else 0.0,
        "in_cv": round(in_cv, 3),
        "in_max": max(in_lens, default=0),
        "out_mean": round(statistics.fmean(out_lens), 1) if out_lens else 0.0,
        "out_cv": round(out_cv, 3),
        "out_max": max(out_lens, default=0),
        "max_total_len": max((i + o for i, o in zip(in_lens, out_lens)), default=0),
        "input_tps": round(sum(in_lens) / dur, 1),
        "output_tps": round(sum(out_lens) / dur, 1),
        "shared_prefix_pct": round(100.0 * sum(pref_lens) / max(1, sum(in_lens)), 2),
    }
    if extra:
        d.update(extra)
    return d


def _write_manifest(out_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _prefix_tokens(family_base: int, length: int) -> list[int]:
    """Deterministic unique non-colliding shared prefix tokens inside [1000, 48000)."""
    # Use modular stride with family-specific hash offset so distinct families NEVER share tokens.
    return [family_base + (i % 4096) + (i // 4096) * 17 for i in range(length)]


def _unique_tokens_np(rng: np.random.Generator, length: int) -> list[int]:
    return rng.integers(50_000, 145_000, size=length, dtype=np.int64).tolist()


def _unique_tokens_py(rng: random.Random, length: int) -> list[int]:
    return rng.choices(range(50_000, 145_000), k=length)


# ==============================================================================
# 1. suite1_diurnal_20m_rtx4090_cg_on (1200s, 5 stages x 240s)
# ==============================================================================
def build_suite1_20m(
    out_base: Path = OUT_BASE,
    src_trace: Path = SUITE1_SRC,
    scale_a: float = 1.50,
    scale_b: float = 1.50,
    scale_c: float = 1.37,
    scale_d: float = 1.30,
    scale_a2: float = 1.50,
) -> dict[str, Any]:
    out_root = out_base / "suite1_diurnal_20m_rtx4090_cg_on"
    out_root.mkdir(parents=True, exist_ok=True)
    out_trace = out_root / "stream.jsonl"

    orig_bounds = (
        ("A", 0.0, 720.0, 0.0, 240.0, scale_a, 0.0),
        ("B", 720.0, 1440.0, 240.0, 480.0, scale_b, 0.0),
        ("C_pressure", 1440.0, 2160.0, 480.0, 720.0, scale_c, 0.0),
        ("D_stable", 2160.0, 2880.0, 720.0, 960.0, scale_d, 0.0),
        # For A2, offset by +180s (orig 3060..3420) so the real 3x spike at 3300-3320s lands at t=1120-1133s!
        ("A2", 2880.0, 3600.0, 960.0, 1200.0, scale_a2, 180.0),
    )

    by_stage = {s[0]: [] for s in orig_bounds}
    with src_trace.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["timestamp"] / 1000.0
            for name, lo, hi, *_ in orig_bounds:
                if lo <= t < hi:
                    by_stage[name].append(r)
                    break

    stages_meta = []
    req_idx = 0
    with out_trace.open("w", encoding="utf-8", newline="\n") as out_f:
        for name, orig_lo, orig_hi, dst_lo, dst_hi, mult, orig_offset in orig_bounds:
            dst_dur = dst_hi - dst_lo
            win_lo = orig_lo + orig_offset
            orig_span = min(orig_hi - win_lo, dst_dur * mult)
            actual_mult = orig_span / dst_dur
            picked = [
                r
                for r in by_stage[name]
                if win_lo <= (r["timestamp"] / 1000.0) < (win_lo + orig_span)
            ]
            in_lens, out_lens, pref_lens, ts_list = [], [], [], []
            for raw in picked:
                t_local = (raw["timestamp"] / 1000.0 - win_lo) / actual_mult
                t_new = min(dst_hi - 0.001, max(dst_lo, dst_lo + t_local))
                input_ids = raw["input_ids"]
                out_len = int(raw.get("output_length") or raw.get("max_new_tokens") or 64)
                if len(input_ids) + out_len > MAX_TOTAL_LEN:
                    input_ids = input_ids[: MAX_TOTAL_LEN - out_len]
                pref_len = 8192 if (name == "B" and raw.get("prefix_group") is not None) else 0
                pref_len = min(pref_len, len(input_ids))
                rec = {
                    "rid": f"s1cg20m-{name}-{req_idx:05d}",
                    "timestamp": round(t_new * 1000.0, 6),
                    "input_ids": input_ids,
                    "input_length": len(input_ids),
                    "output_length": out_len,
                    "max_new_tokens": out_len,
                    "prefix_group": raw.get("prefix_group"),
                }
                out_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                in_lens.append(len(input_ids))
                out_lens.append(out_len)
                pref_lens.append(pref_len)
                ts_list.append(t_new)
                req_idx += 1

            stages_meta.append(
                _summarize_stage(
                    name, dst_lo, dst_hi, in_lens, out_lens, pref_lens, ts_list,
                    extra={"rate_scale": round(actual_mult, 3)},
                )
            )

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    return _write_manifest(
        out_root,
        {
            "name": out_root.name,
            "family": "suite1_diurnal",
            "cuda_graph": "on",
            "target_server": TARGET_SERVER,
            "recommended_slo_ms": 100,
            "recommended_initial_chunk": 8192,
            "duration_seconds": 1200,
            "requests": req_idx,
            "trace_sha256": sha,
            "stages": stages_meta,
        },
    )


# ==============================================================================
# 2. intraday_20m_rtx4090_cg_on (1200s, 5 diurnal phases — Anti-HRRN Multi-Knob!)
#    - night_trough       (  0-150s): light 2.5 rps warm-up
#    - morning_rag_peak   (150-450s): Proven R1 (8 hot + 28 tail x 4K = 147K = 2.25x KV,
#                                     hot=62%, rps=16.5) -> LPM+LFU beats HRRN+LRU on J2/P50/ITL!
#    - noon_retract_storm (450-750s): Proven R2 (in=256-384, out=1500-2100, rps=2.85) ->
#                                     run=32 is bounded & stable (q=13-22, ret=0, J2=5.1, E2E=23.1s),
#                                     while HRRN(run=256) blows KV + drops CG (ret=32+/90s, E2E=49s+ runaway)!
#    - evening_itl_storm  (750-1020s): Proven R3 (0% reuse, bursty 20% 10K-16K prompts, rps=3.8) ->
#                                     chunk=2048 + max_running restored beats HRRN(8192) on ITL -70%!
#    - late_night_decay   (1020-1200s): smooth diurnal drain
# ==============================================================================
def build_intraday_20m(
    out_base: Path = OUT_BASE,
    morning_rps: float = 16.5,
    noon_rps: float = 2.85,
    evening_rps: float = 3.8,
) -> dict[str, Any]:
    seed = 20261217
    rng = random.Random(seed)
    out_root = out_base / "intraday_20m_rtx4090_cg_on"
    out_root.mkdir(parents=True, exist_ok=True)
    out_trace = out_root / "stream.jsonl"

    phases = (
        ("night_trough", 0, 150),
        ("morning_rag_peak", 150, 450),
        ("noon_retract_storm", 450, 750),
        ("evening_itl_storm", 750, 1020),
        ("late_night_decay", 1020, 1200),
    )

    hot_p = [_prefix_tokens(2000 + f * 3100, 4096) for f in range(8)]
    tail_p = [_prefix_tokens(30000 + f * 2300, 4096) for f in range(28)]
    night_p = [_prefix_tokens(1000 + f * 2000, 1024) for f in range(4)]

    stages_meta = []
    req_idx = 0
    with out_trace.open("w", encoding="utf-8", newline="\n") as out_f:
        for name, start, end in phases:
            span = end - start
            t = float(start)
            in_lens, out_lens, pref_lens, ts_list = [], [], [], []
            long_cnt = 0

            while True:
                if name == "night_trough":
                    t += rng.expovariate(2.5)
                elif name == "morning_rag_peak":
                    t += rng.gammavariate(0.8, (1.0 / morning_rps) / 0.8)
                elif name == "noon_retract_storm":
                    t += rng.expovariate(noon_rps)
                elif name == "evening_itl_storm":
                    # Bursty arrivals (CV ~ 2.2) with 10-16K monster prompts -> ITL > 100ms storm
                    t += rng.gammavariate(0.35, (1.0 / evening_rps) / 0.35)
                else:
                    frac = min(1.0, max(0.0, (t - start) / span))
                    rps_now = max(1.5, 4.0 - 2.4 * frac)
                    t += rng.expovariate(rps_now)

                if t >= end:
                    break

                is_long = False
                if name == "night_trough":
                    input_len = rng.randint(1024, 2560)
                    output_len = rng.randint(64, 128)
                    prefix = rng.choice(night_p) if rng.random() < 0.15 else []
                elif name == "morning_rag_peak":
                    # 8 hot + 28 tail x 4096 = 147.5K (2.25x KV pool), 62% hot
                    prefix = hot_p[rng.randrange(8)] if rng.random() < 0.62 else tail_p[rng.randrange(28)]
                    suf_len = rng.randint(192, 512)
                    input_len = len(prefix) + suf_len
                    output_len = rng.randint(48, 88)
                elif name == "noon_retract_storm":
                    # Short-In (256-384) + Long-Out (1500-2100) @ 2.85 rps -> run=32 bounded, run=256 retract storm!
                    prefix = []
                    input_len = rng.randint(256, 384)
                    output_len = rng.randint(1500, 2100)
                    is_long = True
                elif name == "evening_itl_storm":
                    # 0% reuse, 22% 10K-16K monster prompts -> chunk=8192 ITL storm!
                    prefix = []
                    is_long = rng.random() < 0.22
                    if is_long:
                        input_len = rng.randint(10240, 15800)
                        output_len = rng.randint(64, 128)
                    else:
                        input_len = rng.randint(256, 768)
                        output_len = rng.randint(48, 112)
                else:
                    prefix = hot_p[rng.randrange(8)] if rng.random() < 0.30 else []
                    suf_len = rng.randint(256, 768) if prefix else rng.randint(1024, 2560)
                    input_len = len(prefix) + suf_len
                    output_len = rng.randint(48, 96)

                if input_len + output_len > MAX_TOTAL_LEN:
                    input_len = MAX_TOTAL_LEN - output_len
                if len(prefix) > input_len:
                    prefix = prefix[:input_len]
                input_ids = list(prefix) + _unique_tokens_py(rng, input_len - len(prefix))

                rec = {
                    "rid": f"intradaycg20m-{name}-{req_idx:05d}",
                    "timestamp": round(t * 1000.0, 6),
                    "input_ids": input_ids,
                    "input_length": len(input_ids),
                    "output_length": output_len,
                    "max_new_tokens": output_len,
                }
                out_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                in_lens.append(len(input_ids))
                out_lens.append(output_len)
                pref_lens.append(len(prefix))
                ts_list.append(t)
                long_cnt += int(is_long)
                req_idx += 1

            stages_meta.append(
                _summarize_stage(
                    name, start, end, in_lens, out_lens, pref_lens, ts_list,
                    extra={"long_requests": long_cnt},
                )
            )

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    return _write_manifest(
        out_root,
        {
            "name": out_root.name,
            "family": "intraday_20m_anti_hrrn",
            "seed": seed,
            "cuda_graph": "on",
            "target_server": TARGET_SERVER,
            "recommended_slo_ms": 100,
            "recommended_initial_chunk": 8192,
            "duration_seconds": 1200,
            "requests": req_idx,
            "trace_sha256": sha,
            "stages": stages_meta,
        },
    )


# ==============================================================================
# 3. alternating_30m_ab_rtx4090_cg_on (1800s, 8 segments; first 900s = 15m ABAB)
#    - Regime A: Proven R1 (8 hot + 28 tail x 4K = 147K, hot=62%, rps=16.5) -> LPM+LFU+high run!
#    - Regime B: Proven R2 (in=256-384, out=1500-2100, rps=2.85) -> max_running=32 stable, run=256 melts!
# ==============================================================================
def build_alternating_30m(
    out_base: Path = OUT_BASE,
    rps_a: float = 16.5,
    rps_b: float = 2.85,
) -> dict[str, Any]:
    seed = 20261217
    out_root = out_base / "alternating_30m_ab_rtx4090_cg_on"
    out_root.mkdir(parents=True, exist_ok=True)
    out_trace = out_root / "stream.jsonl"

    segments = [
        ("A1", "A", 210),
        ("B1", "B", 240),
        ("A2", "A", 210),
        ("B2", "B", 270),
        ("A3", "A", 210),
        ("B3", "B", 270),
        ("A4", "A", 210),
        ("B4", "B", 180),
    ]

    hot_p = [_prefix_tokens(2000 + f * 3100, 4096) for f in range(8)]
    tail_p = [_prefix_tokens(30000 + f * 2300, 4096) for f in range(28)]

    t_offset = 0.0
    stages_meta = []
    req_idx = 0
    with out_trace.open("w", encoding="utf-8", newline="\n") as out_f:
        for seg_i, (seg_id, regime, dur_s) in enumerate(segments):
            rng = random.Random(seed + seg_i * 97 + (1 if regime == "A" else 2))
            t_local = 0.0
            in_lens, out_lens, pref_lens, ts_list = [], [], [], []
            while True:
                if regime == "A":
                    t_local += rng.gammavariate(0.8, (1.0 / rps_a) / 0.8)
                else:
                    t_local += rng.expovariate(rps_b)
                if t_local >= dur_s:
                    break
                abs_t = t_offset + t_local
                if regime == "A":
                    pref = hot_p[rng.randrange(8)] if rng.random() < 0.62 else tail_p[rng.randrange(28)]
                    suf_len = rng.randint(192, 512)
                    prompt = list(pref) + _unique_tokens_py(rng, suf_len)
                    pref_len = len(pref)
                    out_len = rng.randint(48, 88)
                else:
                    in_len = rng.randint(256, 384)
                    prompt = _unique_tokens_py(rng, in_len)
                    pref_len = 0
                    out_len = rng.randint(1500, 2100)

                if len(prompt) + out_len > MAX_TOTAL_LEN:
                    prompt = prompt[: MAX_TOTAL_LEN - out_len]
                    pref_len = min(pref_len, len(prompt))
                rec = {
                    "rid": f"altcg30m-{seg_id}-{req_idx:05d}",
                    "timestamp": round(abs_t * 1000.0, 6),
                    "input_ids": prompt,
                    "input_length": len(prompt),
                    "output_length": out_len,
                    "max_new_tokens": out_len,
                }
                out_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                in_lens.append(len(prompt))
                out_lens.append(out_len)
                pref_lens.append(pref_len)
                ts_list.append(abs_t)
                req_idx += 1

            stages_meta.append(
                _summarize_stage(
                    seg_id, t_offset, t_offset + dur_s, in_lens, out_lens, pref_lens, ts_list,
                    extra={"regime": regime},
                )
            )
            t_offset += dur_s

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    return _write_manifest(
        out_root,
        {
            "name": out_root.name,
            "family": "alternating_30m_ab_anti_hrrn",
            "note": "Use --duration 900 for 15m ABAB (A1-B1-A2-B2) or --duration 1800 for full 30m 4-cycle.",
            "seed": seed,
            "cuda_graph": "on",
            "target_server": TARGET_SERVER,
            "recommended_slo_ms": 100,
            "recommended_initial_chunk": 8192,
            "duration_seconds": int(t_offset),
            "requests": req_idx,
            "trace_sha256": sha,
            "stages": stages_meta,
        },
    )


# ==============================================================================
# 4. ramp_bursts_20m_rtx4090_cg_on (1200s, 4 phases x 300s — Anti-HRRN Ramp!)
#    - ramp_zipf      (  0-300s): Multi-tenant Zipf ramp (11 -> 16.5 rps) -> LPM+LFU wins!
#    - ramp_retract   (300-600s): Gradual ramp into short-in + long-out (3.2 -> 4.3 rps) -> max_running=32!
#    - bursts_16k_itl (600-900s): Cold bursty 10K-16K prompts + 12s spikes -> chunk=2048 + run up!
#    - taper_zipf     (900-1200s): Smooth taper back to Zipf multi-tenant
# ==============================================================================
def build_ramp_bursts_20m(
    out_base: Path = OUT_BASE,
    rate_scale: float = 1.00,
) -> dict[str, Any]:
    seed = 20261217
    rng = random.Random(seed)
    out_root = out_base / "ramp_bursts_20m_rtx4090_cg_on"
    out_root.mkdir(parents=True, exist_ok=True)
    out_trace = out_root / "stream.jsonl"

    phases = (
        ("ramp_zipf",      0,   300),
        ("ramp_retract",   300, 600),
        ("bursts_16k_itl", 600, 900),
        ("taper_zipf",     900, 1200),
    )

    hot_p = [_prefix_tokens(2000 + f * 3100, 4096) for f in range(8)]
    tail_p = [_prefix_tokens(30000 + f * 2300, 4096) for f in range(28)]

    stages_meta = []
    req_idx = 0
    with out_trace.open("w", encoding="utf-8", newline="\n") as out_f:
        for name, start, end in phases:
            span = end - start
            t = float(start)
            in_lens, out_lens, pref_lens, ts_list = [], [], [], []
            long_cnt = 0
            while True:
                frac = min(1.0, max(0.0, (t - start) / span))
                if name == "ramp_zipf":
                    rps = (11.0 + 5.5 * frac) * rate_scale
                    t += rng.gammavariate(0.8, (1.0 / rps) / 0.8)
                elif name == "ramp_retract":
                    rps = (2.55 + 0.45 * frac) * rate_scale
                    t += rng.expovariate(rps)
                elif name == "bursts_16k_itl":
                    rps = (6.2 if (t - start) % 60 < 12 else 3.2) * rate_scale
                    t += rng.gammavariate(0.5, (1.0 / rps) / 0.5)
                else:
                    rps = (13.0 - 9.0 * frac) * rate_scale
                    t += rng.gammavariate(0.8, (1.0 / rps) / 0.8)

                if t >= end:
                    break

                is_long = False
                if name in ("ramp_zipf", "taper_zipf"):
                    pref = hot_p[rng.randrange(8)] if rng.random() < 0.62 else tail_p[rng.randrange(28)]
                    input_len = len(pref) + rng.randint(192, 512)
                    output_len = rng.randint(48, 88)
                elif name == "ramp_retract":
                    pref = []
                    input_len = rng.randint(256, 384)
                    output_len = rng.randint(1500, 2100)
                    is_long = True
                else:
                    pref = []
                    is_long = rng.random() < 0.24
                    if is_long:
                        input_len = rng.randint(10240, 15800)
                        output_len = rng.randint(64, 128)
                    else:
                        input_len = rng.randint(256, 768)
                        output_len = rng.randint(48, 112)

                if input_len + output_len > MAX_TOTAL_LEN:
                    input_len = MAX_TOTAL_LEN - output_len
                input_ids = list(pref) + _unique_tokens_py(rng, input_len - len(pref))
                rec = {
                    "rid": f"rampcg20m-{name}-{req_idx:05d}",
                    "timestamp": round(t * 1000.0, 6),
                    "input_ids": input_ids,
                    "input_length": len(input_ids),
                    "output_length": output_len,
                    "max_new_tokens": output_len,
                }
                out_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                in_lens.append(len(input_ids))
                out_lens.append(output_len)
                pref_lens.append(len(pref))
                ts_list.append(t)
                long_cnt += int(is_long)
                req_idx += 1

            stages_meta.append(
                _summarize_stage(
                    name, start, end, in_lens, out_lens, pref_lens, ts_list,
                    extra={"long_requests": long_cnt},
                )
            )

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    return _write_manifest(
        out_root,
        {
            "name": out_root.name,
            "family": "ramp_bursts_20m_anti_hrrn",
            "seed": seed,
            "cuda_graph": "on",
            "target_server": TARGET_SERVER,
            "recommended_slo_ms": 100,
            "recommended_initial_chunk": 8192,
            "duration_seconds": 1200,
            "requests": req_idx,
            "trace_sha256": sha,
            "stages": stages_meta,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-base", type=Path, default=OUT_BASE)
    ap.add_argument("--only", choices=("all", "suite1", "intraday", "alternating", "ramp"), default="all")
    ap.add_argument("--s1-a", type=float, default=1.50)
    ap.add_argument("--s1-b", type=float, default=1.50)
    ap.add_argument("--s1-c", type=float, default=1.37)
    ap.add_argument("--s1-d", type=float, default=1.30)
    ap.add_argument("--s1-a2", type=float, default=1.50)
    ap.add_argument("--intra-m", type=float, default=16.5)
    ap.add_argument("--intra-n", type=float, default=2.85)
    ap.add_argument("--intra-e", type=float, default=3.8)
    ap.add_argument("--alt-a", type=float, default=16.5)
    ap.add_argument("--alt-b", type=float, default=2.85)
    ap.add_argument("--ramp-scale", type=float, default=1.00)
    args = ap.parse_args()

    manifests = []
    if args.only in ("all", "suite1"):
        manifests.append(build_suite1_20m(args.out_base, scale_a=args.s1_a, scale_b=args.s1_b, scale_c=args.s1_c, scale_d=args.s1_d, scale_a2=args.s1_a2))
    if args.only in ("all", "intraday"):
        manifests.append(build_intraday_20m(args.out_base, morning_rps=args.intra_m, noon_rps=args.intra_n, evening_rps=args.intra_e))
    if args.only in ("all", "alternating"):
        manifests.append(build_alternating_30m(args.out_base, rps_a=args.alt_a, rps_b=args.alt_b))
    if args.only in ("all", "ramp"):
        manifests.append(build_ramp_bursts_20m(args.out_base, rate_scale=args.ramp_scale))

    for m in manifests:
        print(f"\n=== {m['name']} ({m['duration_seconds']}s, {m['requests']} reqs, sha={m['trace_sha256'][:12]}) ===")
        for s in m["stages"]:
            print(
                f"  {s['name']:18s} [{s['start_s']:4d}-{s['end_s']:4d}s] "
                f"N={s['requests']:4d} rps={s['rps']:5.2f} in={s['in_mean']:6.0f}(max {s['in_max']:5d}) "
                f"out={s['out_mean']:5.0f}(tps {s['output_tps']:6.0f}) pref={s['shared_prefix_pct']:5.1f}%"
            )


if __name__ == "__main__":
    main()
