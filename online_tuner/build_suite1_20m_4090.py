"""Build a 20-minute (1,200s) RTX 4090 (CG OFF, ctx=1536, kv=8192) calibrated replay
directly from frozen `suite1_diurnal/trace.jsonl`.

Preserves ALL 5 core regimes and all 4 transitions of `suite1_diurnal` at 4 min (240s) each:
  1. A          (  0-240s): ultra-bursty (IAT CV ~3.3), bimodal input (20% long, CV ~1.55), 0% prefix sharing
  2. B          (240-480s): steady arrivals (IAT CV ~0.16), 8 prefix groups x 1024 = 8192 = 1.0x KV pool (~86% shared!)
  3. C_pressure (480-720s): low RPS (~2.0), smooth arrivals, LONG outputs (~178 tok avg) -> high decode/KV residency
  4. D_stable   (720-960s): steady high RPS (~6.5), extreme bimodal input (7.1% monster prompts, CV ~2.3), 0% sharing
  5. A2 (+spike)(960-1200s): return to Stage A (tests memory recall) + real 3x transient spike around t~1100s
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

SRC_TRACE = Path(
    r"d:\wechat\xwechat_files\wxid_pd1hq9xqnzo12_c0d2\msg\file\2026-12"
    r"\sglang-frozen-benchmarks-v1\suite1_diurnal\trace.jsonl"
)
OUT_ROOT = Path(__file__).resolve().parent / "datasets" / "suite1_diurnal_20m_rtx4090_cg_off_cal2"

ORIG_STAGES = (
    ("A", 0.0, 720.0),
    ("B", 720.0, 1440.0),
    ("C_pressure", 1440.0, 2160.0),
    ("D_stable", 2160.0, 2880.0),
    ("A2", 2880.0, 3600.0),
)

STAGE_DUR = 240.0
MAX_TOTAL_LEN = 1440  # Safe headroom under serve-v2.sh --context-length 1536


def _clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def _scale_input_ids(row: dict, stage: str) -> tuple[list[int], int]:
    """Scale input_ids proportionally for kv_capacity=8192 & context_length=1536, preserving exact prefix groups."""
    raw_ids = row["input_ids"]
    orig_in = len(raw_ids)
    pg = row.get("prefix_group")

    if stage == "B" and pg is not None:
        # Original Stage B: 8 prefix groups x 8192 = 65536 (1.0x KV pool).
        # Scaled 1/8 for kv=8192: 8 prefix groups x 1024 = 8192 (exact 1.0x KV pool!).
        prefix_len = 1024
        orig_suffix = max(16, orig_in - 8192)
        suffix_len = _clamp_int(orig_suffix * 0.25, 24, 96)
        # Keep the real prefix tokens (first 1024 tokens of this group's prefix) + unique suffix tokens
        prefix = raw_ids[:prefix_len]
        suffix = raw_ids[-suffix_len:]
        return prefix + suffix, prefix_len

    if stage == "B":
        # Stage B cold (40%): scale 1/8
        target_in = _clamp_int(orig_in / 8.0, 32, 420)
        return raw_ids[:target_in], 0

    if stage == "C_pressure":
        # Stage C_pressure: mid-length uniform inputs (1024-4096 -> ~160-630)
        target_in = _clamp_int(orig_in / 6.5, 140, 640)
        return raw_ids[:target_in], 0

    # Stages A, D_stable, A2: extreme bimodal inputs (256-16384 -> ~32-1320, preserving Input CV ~1.6 / ~2.3)
    target_in = _clamp_int(orig_in / 12.2, 32, 1320)
    return raw_ids[:target_in], 0


def _scale_output_len(orig_out: int, stage: str) -> int:
    if stage in ("A", "A2"):
        return _clamp_int(orig_out * 0.60, 18, 76)
    if stage == "B":
        return _clamp_int(orig_out * 0.354, 24, 95)
    if stage == "C_pressure":
        return _clamp_int(orig_out / 5.72, 45, 269)
    # D_stable
    return _clamp_int(orig_out / 5.0, 32, 77)


def _select_and_retime(rows: list[dict], orig_lo: float, stage: str, dst_lo: float):
    """Select exact contiguous or strided slice from original stage and retime into [dst_lo, dst_lo + 240s]."""
    if stage == "A":
        # Full 720s -> 240s (3.0x compression): preserves exact IAT CV ~3.31!
        return [(dst_lo + (r["timestamp"] / 1000.0 - orig_lo) / 3.0, r) for r in rows]

    if stage == "A2":
        # Full 720s -> 240s, proportionally thinning the 20s 3x spike (3300-3320s) into 10s [1098, 1108].
        out = []
        spike_extra_idx = 0
        for r in rows:
            t_orig = r["timestamp"] / 1000.0
            in_spike = 3300.0 <= t_orig < 3320.0
            if in_spike:
                spike_extra_idx += 1
                if spike_extra_idx % 2 == 0:
                    continue
                t_new = dst_lo + 138.0 + (t_orig - 3300.0) * 0.5
            else:
                t_new = dst_lo + (t_orig - orig_lo) / 3.0
            out.append((t_new, r))
        return out

    if stage == "B":
        # 1,920 evenly-strided requests -> 8.00 RPS (~392 tok/s midpoint, balanced 8 prefix groups)
        n_pick = 1920
        picked = [rows[int(i * len(rows) / n_pick)] for i in range(n_pick)]
        return [(dst_lo + (r["timestamp"] / 1000.0 - orig_lo) / 3.0, r) for r in picked]

    if stage == "C_pressure":
        # First 512 requests (~366s) compressed to 240s -> 2.133 RPS (~394 tok/s midpoint)
        picked = rows[:512]
        t_start = picked[0]["timestamp"] / 1000.0
        t_span = max(1.0, (picked[-1]["timestamp"] / 1000.0) - t_start + 0.45)
        scale = STAGE_DUR / t_span
        return [(dst_lo + (r["timestamp"] / 1000.0 - t_start) * scale, r) for r in picked]

    # D_stable: first 1,740 requests (~249s) compressed to 240s -> 7.25 RPS (~395 tok/s midpoint)
    picked = rows[:1740]
    t_start = picked[0]["timestamp"] / 1000.0
    t_span = max(1.0, (picked[-1]["timestamp"] / 1000.0) - t_start + 0.14)
    scale = STAGE_DUR / t_span
    return [(dst_lo + (r["timestamp"] / 1000.0 - t_start) * scale, r) for r in picked]


def build(src_trace: Path = SRC_TRACE, out_root: Path = OUT_ROOT):
    by_stage = {name: [] for name, _, _ in ORIG_STAGES}
    with src_trace.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["timestamp"] / 1000.0
            for name, lo, hi in ORIG_STAGES:
                if lo <= t < hi:
                    by_stage[name].append(r)
                    break

    out_root.mkdir(parents=True, exist_ok=True)
    out_trace = out_root / "stream.jsonl"
    stage_summaries = []
    req_idx = 0

    with out_trace.open("w", encoding="utf-8", newline="\n") as out_f:
        for s_idx, (name, orig_lo, _orig_hi) in enumerate(ORIG_STAGES):
            dst_lo = s_idx * STAGE_DUR
            dst_hi = dst_lo + STAGE_DUR
            timed = _select_and_retime(by_stage[name], orig_lo, name, dst_lo)
            timed.sort(key=lambda x: x[0])

            in_lens, out_lens, pref_lens, ts_list = [], [], [], []
            for t_new, raw in timed:
                t_clamped = min(dst_hi - 0.001, max(dst_lo, t_new))
                input_ids, pref_len = _scale_input_ids(raw, name)
                out_len = _scale_output_len(raw.get("output_length") or raw.get("max_new_tokens") or 64, name)
                if len(input_ids) + out_len > MAX_TOTAL_LEN:
                    input_ids = input_ids[: MAX_TOTAL_LEN - out_len]
                    pref_len = min(pref_len, len(input_ids))

                rec = {
                    "rid": f"s1cal20m-{name}-{req_idx:05d}",
                    "timestamp": round(t_clamped * 1000.0, 6),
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
                ts_list.append(t_clamped)
                req_idx += 1

            iats = [y - x for x, y in zip(ts_list, ts_list[1:])]
            iat_cv = (statistics.pstdev(iats) / statistics.fmean(iats)) if iats else 0.0
            stage_summaries.append({
                "name": name,
                "start_s": int(dst_lo),
                "end_s": int(dst_hi),
                "requests": len(in_lens),
                "rps": round(len(in_lens) / STAGE_DUR, 3),
                "iat_cv": round(iat_cv, 3),
                "in_mean": round(statistics.fmean(in_lens), 1),
                "in_cv": round(statistics.pstdev(in_lens) / statistics.fmean(in_lens), 3),
                "in_max": max(in_lens),
                "out_mean": round(statistics.fmean(out_lens), 1),
                "out_cv": round(statistics.pstdev(out_lens) / statistics.fmean(out_lens), 3),
                "out_max": max(out_lens),
                "max_total_len": max(i + o for i, o in zip(in_lens, out_lens)),
                "output_tps": round(sum(out_lens) / STAGE_DUR, 2),
                "shared_prefix_pct": round(100.0 * sum(pref_lens) / sum(in_lens), 2),
            })

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    manifest = {
        "name": out_root.name,
        "source_suite": "suite1_diurnal",
        "source_sha256": "4108a31754f229a9a03dfabb6189f9344b1336fb39437382071ecb9e47c88a1b",
        "target_server": "RTX 4090 CG OFF (ctx=1536, kv=8192, max_running=8)",
        "duration_seconds": int(len(ORIG_STAGES) * STAGE_DUR),
        "requests": req_idx,
        "trace_sha256": sha,
        "stages": stage_summaries,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_TRACE)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    print(json.dumps(build(args.src, args.out), indent=2))
