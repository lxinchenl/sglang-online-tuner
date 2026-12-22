"""Reusable 3-arm (fixed_fcfs / fixed_hrrn / agent_cold) auditor for CG-ON 65K datasets."""

import argparse
import json
import math
from pathlib import Path
import numpy as np


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def audit_dataset(ds_name: str, res_root: Path, ds_base: Path, slo_ms: float = 100.0):
    ds_dir = ds_base / ds_name
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    dur = int(manifest["duration_seconds"])
    stages = [("ALL", 0, dur)] + [
        (s["name"], int(s["start_s"]), int(s["end_s"])) for s in manifest["stages"]
    ]
    pt_by_rid = {}
    with (ds_dir / "stream.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pt_by_rid[r["rid"]] = r["input_length"]

    arms = tuple(a for a in ("fixed_fcfs", "fixed_hrrn", "agent_cold") if (res_root / ds_name / a / "summary.json").exists())
    results = {}

    print(f"\n==================== {ds_name} ({dur}s) ====================")
    print("--- HARDWARE & RUN INTEGRITY ---")
    for arm in arms:
        d = res_root / ds_name / arm
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        hw = s.get("hardware") or {}
        hp = s.get("hardware_profile") or {}
        tot_ret = sum(sec.get("retract", 0) for sec in s.get("sections", []))
        print(
            f"  {arm:10s}: ok={s.get('successful')}/{s.get('planned')} fail={s.get('failed')} "
            f"restarts={s.get('restarts')} kv_hit={s.get('kv_hit_pct')}% ret={tot_ret:.0f} | "
            f"clk={hw.get('gpu_mean_clock_mhz')}MHz tempMax={hw.get('gpu_max_temp_c')}C "
            f"pwr={hw.get('gpu_mean_power_w')}W isoTPOT={hp.get('isolated_tpot_ms')}ms"
        )

    for arm in arms:
        d = res_root / ds_name / arm
        resps = load_jsonl(d / "responses.jsonl")
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        t0 = min(r["start"] for r in resps)
        rows = []
        for r in resps:
            ts = r.get("tokens") or []
            if not ts:
                continue
            rel = r["start"] - t0
            pt = pt_by_rid.get(r["rid"], 1000)
            ttft_s = ts[0] - r["start"]
            e2e_s = (r["end"] - r["start"]) if r.get("end") is not None else (ts[-1] - r["start"])
            itls = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
            sn = ttft_s / (1.0 + pt / 20000.0)
            tpot = 1000.0 * (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else 0.0
            rows.append(dict(rel=rel, ttft_ms=ttft_s * 1000.0, e2e_ms=e2e_s * 1000.0, s=sn, itls=itls, tpot=tpot))

        arm_stats = {"kv_hit_pct": s.get("kv_hit_pct"), "retract": sum(sec.get("retract", 0) for sec in s.get("sections", []))}
        for name, lo, hi in stages:
            sub = [x for x in rows if lo <= x["rel"] < hi]
            if not sub:
                continue
            ss = [x["s"] for x in sub]
            tt = [x["ttft_ms"] for x in sub]
            e2 = [x["e2e_ms"] for x in sub]
            itls = [g for x in sub for g in x["itls"]]
            arm_stats[name] = dict(
                n=len(sub),
                j2=math.sqrt(float(np.mean([v * v for v in ss]))),
                s_br=100.0 * sum(1 for v in ss if v > 2.0) / len(ss),
                itl_br=100.0 * sum(1 for g in itls if g > slo_ms) / max(1, len(itls)),
                itl_p99=float(np.percentile(itls, 99)) if itls else 0.0,
                tt_avg=float(np.mean(tt)),
                tt_p50=float(np.percentile(tt, 50)),
                tt_p95=float(np.percentile(tt, 95)),
                tt_p99=float(np.percentile(tt, 99)),
                e2_p95=float(np.percentile(e2, 95)),
            )
        results[arm] = arm_stats

    print("\n--- METRICS BY STAGE ---")
    hdr = f"{'Stage':18s} | {'Arm':10s} | {'J2':6s} | {'S>2%':5s} | {'ITL>100%':8s} | {'ITLp99':7s} | {'TTFTp50':7s} | {'TTFTp95':7s} | {'TTFTp99':7s} | {'E2Ep95':7s}"
    print(hdr)
    print("-" * len(hdr))
    for name, _, _ in stages:
        for arm in arms:
            st = results[arm].get(name)
            if not st:
                continue
            print(
                f"{name:18s} | {arm:10s} | {st['j2']:6.3f} | {st['s_br']:4.1f}% | {st['itl_br']:7.2f}% | "
                f"{st['itl_p99']:6.1f}m | {st['tt_p50']:6.0f}m | {st['tt_p95']:6.0f}m | {st['tt_p99']:6.0f}m | {st['e2_p95']:6.0f}m"
            )
        # Print delta of agent_cold vs fixed_hrrn & fixed_fcfs
        c = results.get("agent_cold", {}).get(name)
        h = results.get("fixed_hrrn", {}).get(name)
        f = results.get("fixed_fcfs", {}).get(name)
        if c and h:
            dj_h = 100.0 * (c["j2"] - h["j2"]) / max(1e-9, h["j2"])
            di_h = 100.0 * (c["itl_br"] - h["itl_br"]) / max(1e-9, h["itl_br"])
            dp95_h = 100.0 * (c["tt_p95"] - h["tt_p95"]) / max(1e-9, h["tt_p95"])
            fcfs_note = f"(vs FCFS J2:{100.0*(c['j2']-f['j2'])/max(1e-9,f['j2']):+5.1f}%)" if f else ""
            print(
                f"{'  delta vs HRRN':18s} | {'cold':10s} | {dj_h:+5.1f}% |       | {di_h:+7.1f}% |         |         | {dp95_h:+6.1f}% |         | {fcfs_note}"
            )
        print("-" * len(hdr))

    # Agent cold episodes, switches, knobs, LLM usage
    cold_dir = res_root / ds_name / "agent_cold"
    evs = load_jsonl(cold_dir / "events.jsonl")
    calls = load_jsonl(cold_dir / "llm_calls.jsonl")
    tot_in = sum(((c.get("usage") or {}).get("prompt_tokens") or c.get("prompt_tokens") or 0) for c in calls)
    tot_out = sum(((c.get("usage") or {}).get("completion_tokens") or c.get("completion_tokens") or 0) for c in calls)
    print(f"\n--- AGENT_COLD DECISIONS (LLM calls={len(calls)}, tokens={tot_in+tot_out:,} [in={tot_in:,}, out={tot_out:,}]) ---")
    base_cfg = None
    knobs_touched = set()
    commits = 0
    for e in evs:
        ev = e.get("event")
        t = e.get("t", 0.0)
        if ev == "initial":
            base_cfg = e.get("config") or {}
        elif ev == "episode":
            print(f"  [t={t:6.1f}s] EPISODE trigger={e.get('reason')}")
        elif ev == "switch":
            cfg = e.get("config") or {}
            if base_cfg:
                for k, v in cfg.items():
                    if base_cfg.get(k) != v:
                        knobs_touched.add(k)
            diff = {k: v for k, v in cfg.items() if base_cfg is None or base_cfg.get(k) != v}
            print(f"    [t={t:6.1f}s] switch ({e.get('reason')}): {diff or 'baseline'}")
        elif ev == "trial_result":
            print(f"    [t={t:6.1f}s] trial_result attempt={e.get('attempt')} decision={e.get('decision')}")
        elif ev in ("commit", "budget_exhausted", "inconclusive"):
            if ev == "commit":
                commits += 1
            print(f"  [t={t:6.1f}s] >>> {ev.upper()} config={e.get('config')}")
        elif ev == "dream_error":
            print(f"  [t={t:6.1f}s] WARN dream_error: {e}")
    print(f"  Summary: commits={commits}, knobs_touched={sorted(knobs_touched)}")

    # Save structured audit json for cross-dataset summary later
    audit_out = res_root / ds_name / "audit_summary.json"
    audit_out.write_text(
        json.dumps(
            {
                "dataset": ds_name,
                "duration_seconds": dur,
                "results": results,
                "llm_calls": len(calls),
                "llm_tokens": tot_in + tot_out,
                "commits": commits,
                "knobs_touched": sorted(knobs_touched),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--res-root", type=Path, default=Path(r"e:\infra\sglang-main\experiments\final\results\cg_on_4datasets_final_20261216"))
    ap.add_argument("--ds-base", type=Path, default=Path(r"e:\infra\sglang-main\experiments\final\datasets_cg_on"))
    args = ap.parse_args()
    audit_dataset(args.dataset, args.res_root, args.ds_base)
