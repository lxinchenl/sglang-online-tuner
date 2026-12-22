"""Build a 10-minute (600s) 65K-KV CUDA-Graph-ON replay `suite1_10m_65k_cg` directly from
frozen `suite1_diurnal/trace.jsonl` (preserving original 16K prompts, 8x8192=65536 hot KV set,
and long-output C_pressure!). Supports per-stage rate scaling for RTX 4090 CG-ON calibration.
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
OUT_ROOT = Path(__file__).resolve().parent / "datasets" / "suite1_10m_65k_cg_rtx4090"

STAGES = (
    ("A", 0.0, 720.0, 0.0, 200.0),
    ("B", 720.0, 1440.0, 200.0, 400.0),
    ("C_pressure", 1440.0, 2160.0, 400.0, 600.0),
)
MAX_TOTAL_LEN = 16128  # Safe headroom under --context-length 16384


def build(
    src_trace: Path = SRC_TRACE,
    out_root: Path = OUT_ROOT,
    scale_a: float = 1.5,
    scale_b: float = 1.5,
    scale_c: float = 2.0,
):
    scales = {"A": scale_a, "B": scale_b, "C_pressure": scale_c}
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
            mult = scales[name]
            # Take first (dst_dur * mult) seconds from original stage and compress by mult into dst_dur!
            orig_span = min(720.0, dst_dur * mult)
            picked = [r for r in by_stage[name] if (r["timestamp"] / 1000.0 - orig_lo) < orig_span]
            actual_mult = orig_span / dst_dur

            in_lens, out_lens, pref_lens, ts_list = [], [], [], []
            for raw in picked:
                t_local = (raw["timestamp"] / 1000.0 - orig_lo) / actual_mult
                t_new = min(dst_hi - 0.001, max(dst_lo, dst_lo + t_local))
                input_ids = raw["input_ids"]
                out_len = int(raw.get("output_length") or raw.get("max_new_tokens") or 64)
                if len(input_ids) + out_len > MAX_TOTAL_LEN:
                    input_ids = input_ids[: MAX_TOTAL_LEN - out_len]
                pref_len = 8192 if (name == "B" and raw.get("prefix_group") is not None) else 0
                pref_len = min(pref_len, len(input_ids))

                rec = {
                    "rid": f"s1-10m65k-{name}-{req_idx:05d}",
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

            iats = [y - x for x, y in zip(ts_list, ts_list[1:])]
            iat_cv = (statistics.pstdev(iats) / statistics.fmean(iats)) if iats else 0.0
            stage_summaries.append({
                "name": name,
                "start_s": int(dst_lo),
                "end_s": int(dst_hi),
                "rate_scale": round(actual_mult, 2),
                "requests": len(in_lens),
                "rps": round(len(in_lens) / dst_dur, 3),
                "iat_cv": round(iat_cv, 3),
                "in_mean": round(statistics.fmean(in_lens), 1),
                "in_max": max(in_lens),
                "out_mean": round(statistics.fmean(out_lens), 1),
                "out_max": max(out_lens),
                "max_total_len": max(i + o for i, o in zip(in_lens, out_lens)),
                "output_tps": round(sum(out_lens) / dst_dur, 2),
                "shared_prefix_pct": round(100.0 * sum(pref_lens) / sum(in_lens), 2),
            })

    sha = hashlib.sha256(out_trace.read_bytes()).hexdigest()
    manifest = {
        "name": out_root.name,
        "source_suite": "suite1_diurnal",
        "target_server": "RTX 4090 CG ON (ctx=16384, kv=65536, max_running=256, chunk=8192)",
        "duration_seconds": 600,
        "requests": req_idx,
        "trace_sha256": sha,
        "stages": stage_summaries,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale-a", type=float, default=1.5)
    ap.add_argument("--scale-b", type=float, default=1.5)
    ap.add_argument("--scale-c", type=float, default=2.0)
    args = ap.parse_args()
    print(json.dumps(build(scale_a=args.scale_a, scale_b=args.scale_b, scale_c=args.scale_c), indent=2))
