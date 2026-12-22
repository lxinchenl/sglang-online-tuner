"""Build a 10-minute (600s) 32K-KV / 32-concurrency RTX 4090 (CG OFF, ctx=4608, chunk=2048)
replay `suite1_10m` directly from frozen `suite1_diurnal/trace.jsonl` to unlock ALL 6 knobs:
  1. A          (  0-200s): ultra-bursty + 20% 2.8K-4.0K long prompts -> real ITL SLO breaches at chunk=2048!
  2. B          (200-420s): 8 prefix groups x 4096 = 32,768 = 1.0x KV pool (~88% shared) -> real KV eviction & queueing!
  3. C_pressure (420-600s): long outputs (~420 tok) + mid inputs (~1050 tok) -> 32 reqs x ~1470 > 32K KV -> real retractions!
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
OUT_ROOT = Path(__file__).resolve().parent / "datasets" / "suite1_10m_32k_rtx4090_cg_off"

STAGES = (
    ("A", 0.0, 720.0, 0.0, 200.0),
    ("B", 720.0, 1440.0, 200.0, 420.0),
    ("C_pressure", 1440.0, 2160.0, 420.0, 600.0),
)

MAX_TOTAL_LEN = 4480  # Safe headroom under --context-length 4608


def _clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def _scale_input_ids(row: dict, stage: str) -> tuple[list[int], int]:
    raw_ids = row["input_ids"]
    orig_in = len(raw_ids)
    pg = row.get("prefix_group")

    if stage == "B" and pg is not None:
        # 8 prefix groups x 4096 = 32,768 = EXACTLY 1.0x kv_capacity (half of original 65536)
        prefix_len = 4096
        orig_suffix = max(32, orig_in - 8192)
        suffix_len = _clamp_int(orig_suffix * 0.5, 48, 160)
        return raw_ids[:prefix_len] + raw_ids[-suffix_len:], prefix_len

    if stage == "B":
        target_in = _clamp_int(orig_in * 0.5, 128, 1400)
        return raw_ids[:target_in], 0

    if stage == "C_pressure":
        # Mid-long prompts (500-1700 tok, mean ~1050) so 32 active reqs overflow 32,768 KV pool!
        target_in = _clamp_int(orig_in * 0.42, 420, 1720)
        return raw_ids[:target_in], 0

    # Stage A: 20% 2,600-4,096 tok long prompts (to trigger real ITL breaches at chunk=2048!)
    target_in = _clamp_int(orig_in * 0.25, 96, 4096)
    return raw_ids[:target_in], 0


def _scale_output_len(orig_out: int, stage: str) -> int:
    if stage == "A":
        # Mean ~100 tok -> ~1,100 output tok/s at 11 RPS
        return _clamp_int(orig_out * 1.25, 40, 168)
    if stage == "B":
        # Mean ~110 tok -> ~1,265 output tok/s at 11.5 RPS
        return _clamp_int(orig_out * 0.80, 48, 210)
    # C_pressure: long decode residency (~400 tok avg) -> ~1,360 output tok/s at 3.4 RPS & >32K KV demand!
    return _clamp_int(orig_out * 0.39, 120, 620)


def _select_and_retime(rows: list[dict], orig_lo: float, stage: str, dst_lo: float, dst_dur: float):
    if stage == "A":
        # Compress 720s (1,728 reqs) -> 200s (8.64 RPS, exact IAT CV ~3.31, ~865 tok/s + heavy 4K prefills!)
        scale = dst_dur / 720.0
        return [(dst_lo + (r["timestamp"] / 1000.0 - orig_lo) * scale, r) for r in rows]

    if stage == "B":
        # Take 2,156 evenly-strided requests from B's 3,600 over 220s -> 9.80 RPS (~1,065 output tok/s)
        n_pick = 2156
        picked = [rows[int(i * len(rows) / n_pick)] for i in range(n_pick)]
        scale = dst_dur / 720.0
        return [(dst_lo + (r["timestamp"] / 1000.0 - orig_lo) * scale, r) for r in picked]

    # C_pressure: first 477 requests (~341s) compressed to 180s -> 2.65 RPS (~1,090 output tok/s, bounded high KV!)
    picked = rows[:477]
    t_start = picked[0]["timestamp"] / 1000.0
    t_span = max(1.0, (picked[-1]["timestamp"] / 1000.0) - t_start + 0.5)
    scale = dst_dur / t_span
    return [(dst_lo + (r["timestamp"] / 1000.0 - t_start) * scale, r) for r in picked]


def build(src_trace: Path = SRC_TRACE, out_root: Path = OUT_ROOT):
    by_stage = {s[0]: [] for s in STAGES}
    with src_trace.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["timestamp"] / 1000.0
            for name, lo, hi, _, _ in STAGES:
                if lo <= t < hi:
                    by_stage[name].append(r)
                    break

    out_root.mkdir(parents=True, exist_ok=True)
    out_trace = out_root / "stream.jsonl"
    stage_summaries = []
    req_idx = 0

    with out_trace.open("w", encoding="utf-8", newline="\n") as out_f:
        for name, orig_lo, _orig_hi, dst_lo, dst_hi in STAGES:
            dst_dur = dst_hi - dst_lo
            timed = _select_and_retime(by_stage[name], orig_lo, name, dst_lo, dst_dur)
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
                    "rid": f"s1-10m32k-{name}-{req_idx:05d}",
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
                "rps": round(len(in_lens) / dst_dur, 3),
                "iat_cv": round(iat_cv, 3),
                "in_mean": round(statistics.fmean(in_lens), 1),
                "in_cv": round(statistics.pstdev(in_lens) / statistics.fmean(in_lens), 3),
                "in_max": max(in_lens),
                "out_mean": round(statistics.fmean(out_lens), 1),
                "out_cv": round(statistics.pstdev(out_lens) / statistics.fmean(out_lens), 3),
                "out_max": max(out_lens),
                "max_total_len": max(i + o for i, o in zip(in_lens, out_lens)),
                "output_tps": round(sum(out_lens) / dst_dur, 2),
                "shared_prefix_pct": round(100.0 * sum(pref_lens) / sum(in_lens), 2),
            })

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    manifest = {
        "name": out_root.name,
        "source_suite": "suite1_diurnal",
        "target_server": "RTX 4090 CG OFF (ctx=4608, kv=32768, max_running=32, chunk=2048)",
        "duration_seconds": 600,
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
