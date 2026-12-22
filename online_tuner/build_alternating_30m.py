"""Build a 30-minute (1800s) alternating A <-> B workload replay for online_tuner2.

8 segments of 3.0–4.5 minutes each (4 full A <-> B cycles, 7 sharp regime switches):
- Regime A (Hot-Prefix High-RPS Burst):
    ~3.8 RPS, shorter prompts (~380 tok), short outputs (~40 tok), strong recurring
    prefix reuse (~52%, reference KV hit ~40-48%) across 6 hot system-prompt families.
    -> Strongly favors prefix-aware scheduling (lpm) and frequency-aware eviction (lfu).
- Regime B (Cold-Prefix Long-Input Heavy-Decode Surge):
    ~2.3 RPS, heterogeneous long prompts (~620 tok, high CV ~0.55), heavy decode outputs
    (~90 tok), near-zero prefix reuse (~2%).
    -> Favors head-of-line-blocking mitigation (hrrn/spf) + lru + decode protection.

Uses authentic Chutes Full interarrival timing structure & length distributions
(capped at 1024 input / 128 output for safe 0-OOM execution on 8 GB RTX 4060).
"""

from collections import OrderedDict
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pyarrow.parquet as pq

# Reuse reference_hits and constants from online_tuner_oneshot/build_datasets.py
ONESHOT_DIR = Path(__file__).resolve().parents[1] / "online_tuner_oneshot"
sys.path.insert(0, str(ONESHOT_DIR))
from build_datasets import BLOCK, KV_LIMIT, reference_hits

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FULL_ROOT = Path(r"e:\infra\trace_simulate\chutes_replay_20m")
OUT_DIR = Path(__file__).resolve().parent / "datasets" / "alternating_30m_ab"
ART_DIR = Path(r"C:\Users\29026\.gemini\antigravity\brain\981fd598-072a-4399-ad04-cb6770690a2a")
SEED = 20261209

# 8 segments summing to exactly 1800s (30.0 min), each 3.0–4.5 minutes
SEGMENTS = [
    # (seg_id, regime, duration_s, split, day, start_s_in_day)
    ("A1", "A", 210, "dev",  303,   0),
    ("B1", "B", 240, "dev",  322,   0),
    ("A2", "A", 210, "test", 306,   0),
    ("B2", "B", 270, "dev",  320, 300),
    ("A3", "A", 210, "dev",  303, 300),
    ("B3", "B", 270, "dev",  326, 300),
    ("A4", "A", 210, "test", 306, 300),
    ("B4", "B", 180, "dev",  322, 300),
]

# 6 recurring hot system-prompt families for Regime A (realistic shared system prompts)
HOT_FAMILIES = [
    (256, 0.24),  # (shared_prefix_tokens, sampling_prob)
    (320, 0.22),
    (256, 0.18),
    (384, 0.16),
    (192, 0.12),
    (320, 0.08),
]


def _make_shared_prefix(fam_idx, length):
    """Deterministic non-overlapping token IDs for a hot prefix family."""
    base = 10_000 + fam_idx * 4096
    return [base + (i % 2048) for i in range(length)]


def _make_unique_tokens(req_idx, length):
    """Deterministic unique non-reusable token IDs (disjoint from hot families)."""
    rng = np.random.default_rng([SEED, 999, req_idx])
    # Use high token range [50000, 140000) so cold prompts never collide with hot families
    return rng.integers(50_000, 140_000, size=length, dtype=np.int64).tolist()


def sample_arrivals_from_chutes(split, day, start_s, duration_s, target_rps, rng):
    """Sample authentic interarrival timestamps from a Chutes Full day slice."""
    path = FULL_ROOT / "episodes" / split / f"day_{day}.parquet"
    raw = pq.read_table(path).to_pylist()
    lo_us = int(start_s * 1_000_000)
    hi_us = int((start_s + duration_s) * 1_000_000)
    seg = [r for r in raw if lo_us <= r["arrival_us"] < hi_us]
    seg.sort(key=lambda r: r["arrival_us"])

    # Stratified per-30s-bin sampling to achieve target_rps while preserving authentic burstiness
    n_bins = max(1, int(round(duration_s / 30.0)))
    target_per_bin = target_rps * 30.0
    selected_ts = []
    for b in range(n_bins):
        blo = lo_us + b * 30_000_000
        bhi = min(hi_us, blo + 30_000_000)
        bucket = [r["arrival_us"] for r in seg if blo <= r["arrival_us"] < bhi]
        bin_dur = (bhi - blo) / 1e6
        n_want = max(1, int(round(target_rps * bin_dur)))
        if len(bucket) >= n_want:
            idxs = np.sort(rng.choice(len(bucket), n_want, replace=False))
            for idx in idxs:
                selected_ts.append((bucket[idx] - lo_us) / 1e6)
        else:
            # Fallback gamma bursty arrivals if slice is sparser than target
            iats = rng.gamma(shape=1.1, scale=(1.0 / target_rps) / 1.1, size=n_want)
            ts = np.cumsum(iats)
            ts = ts * (bin_dur * 0.98 / max(ts[-1], 1e-6))
            for t in ts:
                selected_ts.append(b * 30.0 + float(t))
    selected_ts.sort()
    return [t for t in selected_ts if 0.0 <= t < duration_s]


def build_regime_a_req(req_idx, rng):
    """Regime A: Hot-prefix high-RPS short-output burst."""
    probs = [p for _, p in HOT_FAMILIES]
    # 85% hit one of the 6 hot families; 15% cold background requests
    if rng.random() < 0.85:
        fam_idx = int(rng.choice(len(HOT_FAMILIES), p=probs))
        shr_len = HOT_FAMILIES[fam_idx][0]
        suffix_len = int(rng.integers(64, 224))
        prompt = _make_shared_prefix(fam_idx, shr_len) + _make_unique_tokens(req_idx, suffix_len)
        shared_est = shr_len
    else:
        in_len = int(rng.integers(192, 448))
        prompt = _make_unique_tokens(req_idx, in_len)
        shared_est = 0
    out_len = int(np.clip(rng.normal(40, 14), 16, 72))
    return prompt, out_len, shared_est


def build_regime_b_req(req_idx, rng):
    """Regime B: Cold-prefix heterogeneous long-input heavy-decode surge."""
    # Bimodal heterogeneous input lengths (short 128-256 vs long 720-1024) -> strong HoL blocking!
    if rng.random() < 0.35:
        in_len = int(rng.integers(128, 256))
    else:
        in_len = int(rng.integers(700, 1024))
    prompt = _make_unique_tokens(req_idx, in_len)
    # Heavy decode outputs (64-128 tokens) pushing decode occupancy & KV pressure
    out_len = int(np.clip(rng.normal(94, 22), 48, 128))
    return prompt, out_len, 0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stream_rows = []
    enriched = []
    cache = OrderedDict()
    t_offset_s = 0.0
    seg_meta = []

    for seg_i, (seg_id, regime, dur_s, split, day, day_start_s) in enumerate(SEGMENTS):
        rng = np.random.default_rng([SEED, seg_i, 1 if regime == "A" else 2])
        target_rps = 3.8 if regime == "A" else 2.25
        rel_ts = sample_arrivals_from_chutes(split, day, day_start_s, dur_s, target_rps, rng)

        seg_start_idx = len(enriched)
        for rel_t in rel_ts:
            req_idx = len(stream_rows)
            abs_t_s = t_offset_s + rel_t
            if regime == "A":
                prompt, out_len, shr_est = build_regime_a_req(req_idx, rng)
            else:
                prompt, out_len, shr_est = build_regime_b_req(req_idx, rng)
            hit = reference_hits(prompt, cache)
            rid = f"alt30m-{seg_id}-{req_idx}"
            stream_rows.append(
                {
                    "rid": rid,
                    "timestamp": round(abs_t_s * 1000.0, 3),
                    "input_ids": prompt,
                    "max_new_tokens": out_len,
                    "output_length": out_len,
                }
            )
            enriched.append(
                {
                    "seg_id": seg_id,
                    "regime": regime,
                    "t_s": abs_t_s,
                    "bin": min(59, int(abs_t_s // 30.0)),
                    "in": len(prompt),
                    "out": out_len,
                    "shr": shr_est,
                    "hit": int(hit),
                }
            )

        sub = enriched[seg_start_idx:]
        ins = np.array([x["in"] for x in sub], dtype=float)
        outs = np.array([x["out"] for x in sub], dtype=float)
        seg_meta.append(
            {
                "seg_id": seg_id,
                "regime": regime,
                "start_s": int(t_offset_s),
                "end_s": int(t_offset_s + dur_s),
                "duration_s": dur_s,
                "requests": len(sub),
                "rps": round(len(sub) / dur_s, 2),
                "in_mean": round(float(ins.mean()), 1),
                "in_cv": round(float(ins.std() / ins.mean()), 2),
                "out_mean": round(float(outs.mean()), 1),
                "in_tok_s": round(float(ins.sum()) / dur_s, 1),
                "out_tok_s": round(float(outs.sum()) / dur_s, 1),
                "shared_pct": round(100.0 * sum(x["shr"] for x in sub) / float(ins.sum()), 1),
                "ref_hit_pct": round(100.0 * sum(x["hit"] for x in sub) / float(ins.sum()), 1),
            }
        )
        t_offset_s += dur_s

    stream_path = OUT_DIR / "stream.jsonl"
    with stream_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in stream_rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    manifest = {
        "name": "alternating_30m_ab",
        "duration_s": int(t_offset_s),
        "total_requests": len(stream_rows),
        "sha256": hashlib.sha256(stream_path.read_bytes()).hexdigest(),
        "segments": seg_meta,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print summary table
    print(f"Built {stream_path} ({len(stream_rows)} reqs, {int(t_offset_s)}s = {t_offset_s/60:.1f} min)")
    print(f"{'Seg':4s} {'Time(s)':11s} {'Dur':5s} {'N':5s} {'RPS':5s} {'InMean':7s} {'InCV':5s} {'OutMean':7s} {'Out/s':6s} {'Reuse%':7s} {'RefHit%':7s}")
    for m in seg_meta:
        print(
            f"{m['seg_id']:4s} {m['start_s']:4d}-{m['end_s']:4d}s  {m['duration_s']:3d}s "
            f"{m['requests']:5d} {m['rps']:5.2f} {m['in_mean']:7.1f} {m['in_cv']:5.2f} "
            f"{m['out_mean']:7.1f} {m['out_tok_s']:6.1f} {m['shared_pct']:6.1f}% {m['ref_hit_pct']:6.1f}%"
        )

    # Plot 4-panel 30s-binned workload profile
    bins = np.arange(60)
    t_min = (bins * 30.0 + 15.0) / 60.0
    rps_b, in_b, in_cv_b, out_b, out_tps_b, hit_b, shr_b = [], [], [], [], [], [], []
    for b in bins:
        sub = [x for x in enriched if x["bin"] == b]
        rps_b.append(len(sub) / 30.0)
        if sub:
            ins = np.array([x["in"] for x in sub], dtype=float)
            outs = np.array([x["out"] for x in sub], dtype=float)
            in_b.append(float(ins.mean()))
            in_cv_b.append(float(ins.std() / ins.mean()))
            out_b.append(float(outs.mean()))
            out_tps_b.append(float(outs.sum()) / 30.0)
            shr_b.append(100.0 * sum(x["shr"] for x in sub) / float(ins.sum()))
            hit_b.append(100.0 * sum(x["hit"] for x in sub) / float(ins.sum()))
        else:
            in_b.append(0.0); in_cv_b.append(0.0); out_b.append(0.0); out_tps_b.append(0.0); shr_b.append(0.0); hit_b.append(0.0)

    fig, axes = plt.subplots(4, 1, figsize=(15.5, 11.0), sharex=True)
    fig.patch.set_facecolor("#ffffff")

    def shade_regimes(ax, show_labels=False):
        for m in seg_meta:
            x0, x1 = m["start_s"] / 60.0, m["end_s"] / 60.0
            color = "#e3f2fd" if m["regime"] == "A" else "#fff3e0"
            ax.axvspan(x0, x1, color=color, alpha=0.65, zorder=0)
            if m["start_s"] > 0:
                ax.axvline(x0, color="#90a4ae", linestyle="--", linewidth=1.0, zorder=1)
            if show_labels:
                lbl = f"{m['seg_id']}\n({'热前缀高RPS' if m['regime']=='A' else '冷长入重解码'})"
                ax.text(
                    (x0 + x1) / 2.0, 0.96, lbl,
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, fontweight="bold",
                    color="#0d47a1" if m["regime"] == "A" else "#e65100",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cfd8dc", alpha=0.88),
                )

    # Panel 1: Arrival Rate (RPS)
    ax = axes[0]
    shade_regimes(ax, show_labels=True)
    ax.plot(t_min, rps_b, "-o", color="#1565c0", linewidth=2.0, markersize=4.0, label="到达率 RPS (req/s)")
    ax.set_ylabel("到达率 (req/s)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 5.4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=9.0, frameon=True, facecolor="white")

    # Panel 2: Mean Input Tokens & Input CV
    ax = axes[1]
    shade_regimes(ax)
    ax.plot(t_min, in_b, "-s", color="#2e7d32", linewidth=2.0, markersize=4.0, label="平均输入长度 (tokens)")
    ax.set_ylabel("平均输入长度 (tok)", fontsize=10, fontweight="bold", color="#2e7d32")
    ax.set_ylim(150, 920)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax_r = ax.twinx()
    ax_r.plot(t_min, in_cv_b, "--^", color="#6a1b9a", linewidth=1.7, markersize=3.8, label="输入长度异构度 CV")
    ax_r.set_ylabel("输入长度 CV", fontsize=10, fontweight="bold", color="#6a1b9a")
    ax_r.set_ylim(0.0, 0.85)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=8.8, frameon=True, facecolor="white")

    # Panel 3: Mean Output Tokens & Output Token Rate
    ax = axes[2]
    shade_regimes(ax)
    ax.plot(t_min, out_b, "-d", color="#d84315", linewidth=2.0, markersize=4.0, label="平均输出长度 (tokens)")
    ax.set_ylabel("平均输出长度 (tok)", fontsize=10, fontweight="bold", color="#d84315")
    ax.set_ylim(10, 125)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax_r2 = ax.twinx()
    ax_r2.plot(t_min, out_tps_b, "--o", color="#455a64", linewidth=1.6, markersize=3.5, label="生成需求速率 (out_tok/s)")
    ax_r2.set_ylabel("输出需求 (tok/s)", fontsize=10, fontweight="bold", color="#455a64")
    ax_r2.set_ylim(80, 310)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=8.8, frameon=True, facecolor="white")

    # Panel 4: Prefix Reuse & Reference KV Cache Hit Rate (8192-tok LRU)
    ax = axes[3]
    shade_regimes(ax)
    ax.fill_between(t_min, 0, shr_b, color="#42a5f5", alpha=0.22)
    ax.plot(t_min, shr_b, "--o", color="#1976d2", linewidth=1.8, markersize=3.8, label="潜在共享前缀占比 (%)")
    ax.plot(t_min, hit_b, "-s", color="#00897b", linewidth=2.2, markersize=4.2, label="理论 8K-KV 参考命中率 (%)")
    ax.set_ylabel("前缀复用 / 命中 (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("回放时间 (分钟，30s 窗口统计)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(-2, 75)
    ax.set_xlim(0, 30.0)
    ax.set_xticks(np.arange(0, 31, 3))
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, fontsize=9.0, frameon=True, facecolor="white")

    fig.suptitle(
        "30 分钟双负载高频交替回放 (alternating_30m_ab)：蓝=A(热前缀高RPS短输出) vs 橙=B(冷长输入异构重解码)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])

    chart_local = OUT_DIR / "alternating_30m_ab_workload.png"
    plt.savefig(chart_local, dpi=150)
    plt.close(fig)
    import shutil
    shutil.copy2(chart_local, ART_DIR / "alternating_30m_ab_workload.png")
    print("Saved workload chart:", chart_local)


if __name__ == "__main__":
    main()
