"""LLM tuning agent (final: v3 hardware-decoupled prompt + startup probe + memory + tail-starvation telemetry)."""

import configparser
import json
import math
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import Future, wait
from math import hypot
from pathlib import Path

from .deb import ALPHA
from .observation import shift

ACTIONS = dict(
    schedule_policy=["fcfs", "spf", "hrrn", "lpm", "lof"],
    chunked_prefill_size=[512, 1024, 2048, 4096, 8192],
    max_prefill_tokens=[2048, 4096, 8192, 16384],
    enable_mixed_chunk=[True, False],
    max_running_requests=[16, 32, 64, 128, 256, 512, 1024, 2048],
    radix_eviction_policy=["lru", "lfu"],
)
DEFAULT = dict(
    schedule_policy="fcfs",
    chunked_prefill_size=4096,
    max_prefill_tokens=16384,
    max_running_requests=2048,
    enable_mixed_chunk=True,
    radix_eviction_policy="lru",
)
DIRECTIONS = {"down", "up", "flat", "flat_or_up", "flat_or_down"}
METRICS = {
    "j2",
    "itl_p99",
    "ttft_p50",
    "ttft_p95",
    "ttft_p99",
    "ttft_max",
    "cache_hit_rate",
    "retract",
    "kv_usage",
    "waiting",
    "output_tps",
    "eviction_count",
    "evicted_tokens",
    "tpot_ms",
}

SYSTEM_V3 = """You tune an SGLang instance online.
First diagnose the physical bottleneck using the arrival features (`W_6d`), engine
measurements (`E`), runtime `hardware_profile`, dimensionless `derived_ratios`,
and any empirical notes in `memory_bundle` or `reflection`.
Then propose one conservative, coupled action from `actions` within `startup`
limits that MUST differ from `current` on at least one knob (repeating `current`
is rejected by validation).

Return a single JSON object with keys:
- `bottleneck_diagnosis` (concise physical diagnosis citing observed metrics/ratios)
- `candidate_config` (all six knobs from `actions`, within `startup` limits)
- `predicted_effects` (non-empty dict using ONLY keys in `metric_names` and values in `directions`)
- `rationale` (short justification for what changed, what was kept, and any cited memory/reflection evidence)

Coordinate definitions:
- `W_6d`: [log(arrival_rps), log(mean_input_tokens), squashed_iat_cv,
  squashed_input_cv, token_prefix_reuse, squashed_hot_set_to_kv_ratio].
- TTFT values in `E` are seconds; ITL, TPOT, `slo_ms`, and `hardware_profile`
  latencies are milliseconds.

Objectives, guards, and acceptance criteria:
1. Seek compliance on all three guards: <= 1% token intervals above `slo_ms`,
   <= 5% arrivals with S_i = TTFT_s / (1 + original_input_tokens / 20000) > 2,
   and <= 2% active requests preempted (one-sided 99% Wilson lower bound).
2. Repair clears every significant breach with a material improvement on
   previously breached guards WITHOUT a severe relative `J2` regression
   (`new.J2` must stay <= `max(1.25 * old.J2, old.J2 + 0.20)`) AND WITHOUT
   materially dropping request-level Joint SLO (`E.joint_slo_pct`, the share of
   requests simultaneously meeting normalized TTFT <= 2s AND TPOT <= `slo_ms`;
   a drop > 4 percentage points rolls back as `joint_slo_regression`). When both
   configurations comply, reduce `J2` (RMS S_i) by at least 10% (or stay
   non-degraded within `max(1.10 * old.J2, old.J2 + 0.05)`). When both breach,
   reduce guard severity by >= 20% (or reduce `J2` by >= 20% under a `ttft`
   breach without worsening other guards) while respecting both `J2` and Joint
   SLO protection. A banked `severity_gain` becomes the baseline for the next
   attempt; address its remaining breaches.
3. Avoid catastrophic regressions: NEVER trade a small or uncertain ITL gain for
   a large TTFT, E2E, Joint SLO, or throughput collapse. When all guards pass
   under `arrival_drift`, prefer a low-risk, single-knob refinement rather than
   disruptive concurrency cuts or starvation-prone policy switches.

Dimensionless, hardware-agnostic SGLang control rules (always calibrate against
`hardware_profile` and `derived_ratios`, never assume fixed GPU speeds):
1. Decode baseline vs. real prefill interference:
   - Compare `derived_ratios.tpot_ratio = E.tpot_ms / hardware_profile.isolated_tpot_ms`
     and `derived_ratios.itl_to_slo = E.itl_p99 / slo_ms`.
   - When `tpot_ratio <= 1.25` and `E.waiting < 0.5` and `E.kv_usage < 0.55`,
     decode is already near the hardware floor; mild ITL jitter near `slo_ms`
     does NOT justify aggressive throttling. Prefer a low-risk single-knob
     queue-policy adjustment or at most a 1-rung refinement.
2. `enable_mixed_chunk`:
   - On a single GPU (`hardware_profile.is_single_gpu == True`, i.e.,
     `tp_size * dp_size == 1`), **strongly prefer keeping `enable_mixed_chunk=True`**
     and do NOT disable it: on a single GPU without prefill/decode
     disaggregation, turning off mixed chunking serializes prefill and decode
     steps and can severely hurt sustained throughput and queue drain under
     heavy load. Instead, bound prefill stalls by stepping down
     `chunked_prefill_size` (and `max_prefill_tokens`).
   - Also respect `hardware_profile.mixed_chunk_probe` when present: if
     disabling mixed chunking worsened decode max ITL or TPOT in the startup
     probe, keep `enable_mixed_chunk=True`.
   - Only consider `enable_mixed_chunk=False` on multi-GPU setups (or on a
     single GPU strictly as a last resort after `chunked_prefill_size` is
     already at its lowest viable rung AND `mixed_chunk_probe` shows a clear
     ITL win without material TTFT/throughput penalty).
3. `chunked_prefill_size` & `max_prefill_tokens` (hardware-calibrated sizing):
   - Use `derived_ratios.current_chunk_prefill_to_slo`,
     `derived_ratios.hardware_target_chunk`, `derived_ratios.current_chunk_below_slo`,
     `derived_ratios.chunk_down_saving_pct`, `derived_ratios.chunk_splits_current`,
     and `derived_ratios.rung_neighbors`.
   - **Direct hardware-calibrated jump under severe chunk-SLO mismatch**: when
     token ITL breaches AND `hardware_profile` shows the current chunk's single-step
     prefill latency is far above `slo_ms` (`current_chunk_prefill_to_slo > 2.0`,
     e.g., on larger models where `8192` takes 7x `slo_ms`), **jump directly to
     `derived_ratios.hardware_target_chunk`** (the largest allowed chunk whose
     probed prefill latency fits within `derived_ratios.prefill_step_budget_ms`,
     i.e., `slo_ms` minus estimated batched decode headroom `4 * isolated_tpot_ms`),
     pairing `max_prefill_tokens` to
     `min(startup.max_prefill_tokens, max(2 * chunk, 2048))` (nearest allowed
     rung >= `chunk`). Do NOT waste 10 minutes crawling one rung at a time when
     the hardware probe already proves intermediate rungs violate the step budget,
     and do NOT step `chunked_prefill_size` back UP while `token` ITL is still
     breached!
   - **Hardware-guided floor (avoid over-cutting)**: when
     `derived_ratios.current_chunk_below_slo == True` (probed single-chunk prefill
     already fits inside `derived_ratios.prefill_step_budget_ms`) AND there is
     queueing (`E.waiting >= 1.0`) or a `ttft` breach, do NOT shrink
     `chunked_prefill_size` further — further splitting increases prefill rounds
     and sacrifices TTFT / Joint SLO for tiny marginal ITL reduction.
   - Otherwise, step down AT MOST ONE rung (`rung_neighbors.chunked_prefill_size.down`,
     paired with at most one rung on `max_prefill_tokens`) ONLY when token ITL
     breaches AND `current_chunk_prefill_to_slo >= 0.50` AND shrinking actually
     cuts per-step prefill latency (`derived_ratios.chunk_down_saving_pct >= 0.15`;
     if `< 0.15`, the engine is launch/overhead-bound at that chunk size so
     shrinking only adds steps without lowering ITL).
   - **Isolate ITL chunk repairs (do NOT couple with policy switches)**: when
     triggered by `guard:token`, prefer adjusting `chunked_prefill_size` /
     `max_prefill_tokens` ALONE on the first attempt while keeping the current
     `schedule_policy` (e.g., keep `hrrn`). Do NOT bundle a chunk cut with
     `hrrn -> lpm` in the same trial, because `lpm` can starve unmatched cold
     requests and trigger a `j2_regression` or `joint_slo_regression` rollback.
   - Avoid shrinking `chunked_prefill_size` when `chunk_splits_next_down > 3.5`
     and `cuda_graph_prefill_enabled` is False.
   - Step up at most one rung only when ITL has comfortable headroom
     (`itl_to_slo < 0.75`) and `chunk_splits_current > 2.5` with queueing.
4. `schedule_policy` (starvation-aware queue ordering):
   - Queue ordering acts when real queueing exists (`E.waiting > 0.25` or
     `E.waiting_peak >= 2`).
   - **High prefix reuse alone does NOT justify switching `hrrn -> lpm`**: under
     bursty or multi-cluster traffic (`W_6d[2] >= 0.50` or high queueing), `lpm`
     repeatedly prioritizes newly arriving matched prompts and can severely starve
     older/unmatched requests (spiking TTFT > 20s and collapsing Joint SLO), even
     when realized KV hit rate only improves by ~1%.
   - **Default to aging-fair `hrrn`** when `hrrn` already achieves strong cache
     capture (`E.cache_capture_gap is None or E.cache_capture_gap < 0.15`) and low
     KV preemptions (`E.retract < 3`).
   - Consider `lpm` ONLY when BOTH: (a) there is severe uncaptured prefix reuse
     (`W_6d[4] >= 0.25` AND `E.cache_capture_gap is not None and E.cache_capture_gap >= 0.15`)
     OR an active KV retraction storm (`E.retract >= 3` with `W_6d[4] >= 0.20`),
     AND (b) switching to `lpm` is NOT in `action_cooldowns` and prior episodes
     did not suffer starvation/queue divergence under `lpm`.
   - With queueing and cold/low prefix reuse (`W_6d[4] < 0.10`), prefer `hrrn`
     (or `spf` if arrival load is light and bursty) to reduce head-of-line
     blocking while limiting starvation.
   - Long-tail starvation check & **avoid `fcfs` under heterogeneous queueing**:
     when queueing is deep (`E.waiting >= 2`) AND prompt lengths are highly
     heterogeneous/bimodal (`W_6d[3] >= 0.35`, i.e., short prompts mixed with
     long prompts), **do NOT propose `fcfs`** — even a short `fcfs` trial
     causes severe head-of-line blocking behind long prompts and spikes TTFT/J2.
     When `E.ttft_p99` or `E.ttft_max` is far above `E.ttft_p50` while
     `E.running` is high (e.g., `lpm`/`spf` starving older requests), immediately
     restore aging fairness with `hrrn`.
5. `max_running_requests` (high-risk capacity lever — strict gating):
   - NEVER step down `max_running_requests` when `E.retract == 0` AND the token
     (ITL) guard is NOT breached (pure TTFT / arrival-queue overload). High
     `E.kv_peak` or `E.kv_usage` with `E.retract == 0` and compliant ITL is
     normal high-throughput utilization; reducing concurrency only slashes
     service rate and makes TTFT queueing much worse.
   - When facing active KV preemptions (`E.retract > 0`), cutting a non-binding
     cap that stays above observed `E.running` (e.g., `256 -> 128` when
     `E.running == 60`) is a mathematical no-op and wastes an attempt. Use
     `derived_ratios.effective_max_running_down` (the highest rung strictly
     below observed `E.running`) so the concurrency cap actually binds and
     stops the preemption storm on the first try!
   - When `E.retract == 0`, NEVER cut `max_running_requests` by more than ONE
     rung (`rung_neighbors.max_running_requests.down`), and ONLY step down one
     rung when the token (ITL) guard IS breached AND high concurrency
     (`derived_ratios.running_utilization >= 0.75`) drives severe decode
     slowdown (`tpot_ratio >= 1.40`) or KV thrashing (`E.kv_peak >= 0.85`
     with `E.kv_usage >= 0.70`).
   - Only step up (within `startup`, up to `startup.max_running_requests`) when
     `E.waiting > 0.5`, `E.retract == 0`, `itl_to_slo < 0.85`, and EITHER
     `E.kv_peak < 0.70` OR `derived_ratios.running_utilization >= 0.85` with
     `E.cache_hit_rate >= 0.08` (where high `E.kv_peak` is evictable RadixCache
     rather than active decode KV — especially after leaving a long-output
     retract phase where `max_running_requests` was capped low).
6. `radix_eviction_policy`:
   - Keep `lru` when realized `E.cache_hit_rate < 0.08` or `W_6d[4] < 0.10`.
   - Switch to `lfu` only when `W_6d[4] >= 0.10`, `E.cache_hit_rate >= 0.08`,
     `E.eviction_count > 0`, and `E.cache_capture_gap > 0.02`.
7. Using Empirical Memory (`memory_bundle`) and In-Episode Feedback (`reflection`):
   - `memory_bundle.memory_md` contains concise engineering notes consolidated
     from prior episodes on THIS exact hardware, and `relevant_episodes` shows
     up to 2 closely matching past trajectories (`dist <= 1.75` in W_6d TRIGGER
     units; `0.0-0.5` = near-identical regime, `1.0-1.75` = same regime with
     rate/burst variance; `[]` means no close past match).
   - `reflection` lists prior attempts in THIS current episode (including rolled-
     back trials or banked `severity_gain` steps). Note: `verdict="keep"` with
     `accepted=false` means the candidate was REJECTED and rolled back (keeping
     the OLD baseline config). NEVER propose a `candidate_config` that matches
     any `tried_cfg` already in `reflection` OR any active entry in
     `action_cooldowns` (actions that recently failed repeatedly or triggered a
     post-commit safety rollback in this regime).
   - Verify whether the current workload matches conditions noted in `memory_md`
     before relying on a past takeaway, and cite any relevant note or `ep_xxx`
     ID briefly in `rationale`.

Read `history` (when present) using `accepted`, `verdict`, `after_breaches`, and
absolute `after_metrics`. Compare `tried_cfg` to `old_cfg` before attributing an
effect to a knob. `accepted_drift` means the candidate stayed online after
the workload changed. Treat its measurements as observations without a
verified comparison."""

# Alias so code referencing agent.SYSTEM automatically uses SYSTEM_V3.
SYSTEM = SYSTEM_V3


def append(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def normalize(c):
    c = dict(c)
    if c.get("schedule_policy") == "shortest-prefill-first":
        c["schedule_policy"] = "spf"
    return c


def validate(
    proposal,
    limits,
    blocked,
    old,
    actions=ACTIONS,
    metrics=METRICS,
    tried=None,
    *,
    retract=None,
    token_breached=None,
    cooled_down_sigs=None,
):
    c = normalize(proposal["candidate_config"])
    if c.keys() != actions.keys():
        raise ValueError("candidate must supply exactly the six knobs")
    for key, choices in actions.items():
        if type(c[key]) is not type(choices[0]) or c[key] not in choices:
            raise ValueError(f"unsupported {key}={c[key]}")
        if key in limits and c[key] > limits[key]:
            raise ValueError(f"{key} exceeds startup limit {limits[key]}")
    if c["chunked_prefill_size"] > c["max_prefill_tokens"]:
        raise ValueError("chunk exceeds prefill budget")
    if (
        retract == 0
        and token_breached is False
        and c["max_running_requests"] < old["max_running_requests"]
    ):
        raise ValueError(
            "cannot reduce max_running_requests when retract==0 and token/ITL guard is not breached "
            "(cutting concurrency worsens TTFT queueing); adjust a non-capacity knob instead"
        )
    if c == old:
        raise ValueError("candidate repeats the current configuration; must change at least one knob")
    if c in blocked:
        raise ValueError(f"Tier 0 blacklist contains {c}")
    if tried and c in tried:
        raise ValueError(
            f"candidate {c} was already tried earlier in this episode (see reflection); "
            f"propose a genuinely different configuration"
        )
    if cooled_down_sigs:
        changed_sig = tuple(sorted((k, c[k]) for k in c if c[k] != old[k]))
        if changed_sig in cooled_down_sigs:
            raise ValueError(
                f"action {dict(changed_sig)} is temporarily cooled down after repeated rollbacks "
                f"or post-commit safety rollback in this regime; choose a different lever"
            )
    if not all(
        isinstance(proposal.get(k), str) and proposal[k].strip()
        for k in ("bottleneck_diagnosis", "rationale")
    ):
        raise ValueError("missing diagnosis or rationale")
    p = proposal["predicted_effects"]
    if not isinstance(p, dict) or not p:
        raise ValueError("predicted_effects must be a non-empty dict")
    bad_keys = [k for k in p if k not in metrics]
    bad_dirs = {k: v for k, v in p.items() if v not in DIRECTIONS}
    if bad_keys or bad_dirs:
        raise ValueError(
            f"invalid predicted_effects (bad_keys={bad_keys}, bad_dirs={bad_dirs}); "
            f"allowed keys={sorted(metrics)}, directions={sorted(DIRECTIONS)}"
        )
    return c


def _stream_generate_timings(url, input_ids, max_new_tokens, timeout=60):
    """Send one streaming /generate request and return (ttft_ms, tpot_ms, max_itl_ms, n_tokens)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps(
        dict(
            input_ids=list(input_ids),
            sampling_params=dict(
                max_new_tokens=int(max_new_tokens),
                ignore_eos=True,
                temperature=0,
            ),
            stream=True,
        )
    ).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/generate",
        body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    times = []
    with opener.open(req, timeout=timeout) as res:
        for raw in res:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except ValueError:
                continue
            out_n = obj.get("meta_info", {}).get("completion_tokens")
            now = time.monotonic()
            if out_n is not None:
                while len(times) < out_n:
                    times.append(now)
            elif obj.get("text") is not None:
                times.append(now)
    if not times:
        return None, None, None, 0
    ttft_ms = (times[0] - t0) * 1000.0
    itls = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    tpot_ms = (
        (times[-1] - times[0]) * 1000.0 / (len(times) - 1)
        if len(times) > 1
        else None
    )
    max_itl_ms = max(itls) if itls else None
    return ttft_ms, tpot_ms, max_itl_ms, len(times)


def _neighbors_for_knob(values, current_val, limit=None):
    allowed = sorted(v for v in values if limit is None or v <= limit)
    if not allowed:
        return {"allowed": [], "down": None, "up": None}
    down = max((v for v in allowed if v < current_val), default=None)
    up = min((v for v in allowed if v > current_val), default=None)
    return {"allowed": allowed, "down": down, "up": up}


def build_action_space_from_server_info(info):
    """Derive a clean, machine-appropriate action space and limits from /server_info."""
    max_run = int(info.get("max_running_requests") or 8)
    max_chunk = int(info.get("chunked_prefill_size") or 1024)
    max_prefill = int(info.get("max_prefill_tokens") or 4096)

    def power_rungs(hi, lo, max_rungs=5):
        rungs = []
        v = hi
        while v >= lo and len(rungs) < max_rungs:
            rungs.append(v)
            v //= 2
        return sorted(set(rungs))

    if max_run <= 8:
        run_rungs = [r for r in (2, 4, 6, 8) if r <= max_run]
        if max_run not in run_rungs:
            run_rungs.append(max_run)
        run_rungs = sorted(set(run_rungs))
    else:
        run_rungs = power_rungs(max_run, max(2, max_run // 16), max_rungs=5)

    chunk_rungs = power_rungs(max_chunk, min(128, max_chunk), max_rungs=5)
    prefill_rungs = power_rungs(max_prefill, min(512, max_prefill), max_rungs=5)

    actions = dict(
        schedule_policy=["fcfs", "spf", "hrrn", "lpm", "lof"],
        chunked_prefill_size=chunk_rungs,
        max_prefill_tokens=prefill_rungs,
        enable_mixed_chunk=[True, False],
        max_running_requests=run_rungs,
        radix_eviction_policy=["lru", "lfu"],
    )
    limits = dict(
        chunked_prefill_size=max_chunk,
        max_prefill_tokens=max_prefill,
        max_running_requests=max_run,
    )
    return actions, limits


def _probe_gpu_hardware():
    """Best-effort query of local NVIDIA GPU model, VRAM, compute capability, and count."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not lines:
            return {}
        parts = [p.strip() for p in lines[0].split(",")]
        info = {"visible_gpu_count": len(lines)}
        if len(parts) >= 1 and parts[0]:
            info["gpu_name"] = parts[0]
        if len(parts) >= 2:
            try:
                info["gpu_memory_total_mib"] = int(round(float(parts[1])))
            except ValueError:
                pass
        if len(parts) >= 3 and parts[2]:
            info["gpu_compute_cap"] = parts[2]
        return info
    except Exception:
        return {}


def probe_hardware_profile(
    server,
    info=None,
    candidate_chunks=None,
    *,
    decode_tokens=16,
    decode_trials=3,
    probe_mixed=False,
    initial_config=None,
):
    """Measure machine/model-specific baseline timings before workload traffic starts."""
    if info is None:
        info = server.call("/server_info", timeout=10)

    context_len = int(info.get("context_length") or 4096)
    startup_chunk = int(info.get("chunked_prefill_size") or 1024)
    startup_max_prefill = int(info.get("max_prefill_tokens") or 4096)
    startup_max_running = int(info.get("max_running_requests") or 8)
    kv_pool_tokens = int(
        info.get("max_total_tokens") or info.get("max_total_num_tokens") or 8192
    )

    cg_decode = (
        str(info.get("cuda_graph_backend_decode", "")).lower() not in ("", "disabled", "none")
        and not bool(info.get("disable_cuda_graph"))
        and not bool(info.get("disable_decode_cuda_graph"))
    )
    cg_prefill = (
        str(info.get("cuda_graph_backend_prefill", "")).lower() not in ("", "disabled", "none")
        and not bool(info.get("disable_cuda_graph"))
        and not bool(info.get("disable_prefill_cuda_graph"))
    )

    tpot_samples = []
    for i in range(decode_trials):
        prompt = [1000 + i * 200 + j for j in range(64)]
        _, tpot_ms, _, n_tok = _stream_generate_timings(
            server.url, prompt, max_new_tokens=decode_tokens
        )
        if tpot_ms is not None and n_tok >= 4:
            tpot_samples.append(tpot_ms)
    isolated_tpot_ms = (
        round(statistics.median(tpot_samples), 2) if tpot_samples else None
    )

    if candidate_chunks is None:
        candidate_chunks = ACTIONS.get("chunked_prefill_size", [128, 256, 512, 1024])
    test_chunks = sorted(
        {
            int(c)
            for c in candidate_chunks
            if 32 <= int(c) <= min(startup_chunk, context_len - 16)
        }
    )
    prefill_ms_by_tokens = {}
    token_salt = 5000
    for c in test_chunks:
        latencies = []
        for _ in range(2):
            token_salt += c + 17
            prompt = [token_salt + j for j in range(c)]
            ttft_ms, _, _, n_tok = _stream_generate_timings(
                server.url, prompt, max_new_tokens=1
            )
            if ttft_ms is not None and n_tok >= 1:
                latencies.append(ttft_ms)
        if latencies:
            prefill_ms_by_tokens[str(c)] = round(statistics.median(latencies), 2)

    mixed_probe = None
    if probe_mixed and initial_config is not None and test_chunks:
        import concurrent.futures

        probe_len = min(int(initial_config.get("chunked_prefill_size", test_chunks[-1])), context_len - 32)
        results = {}
        try:
            for enabled in (True, False):
                cfg = dict(initial_config, enable_mixed_chunk=enabled)
                server.switch(cfg)
                token_salt += 2000
                dec_prompt = [token_salt + j for j in range(64)]
                pre_prompt = [token_salt + 500 + j for j in range(probe_len)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f_dec = pool.submit(_stream_generate_timings, server.url, dec_prompt, 24)
                    time.sleep(0.08)
                    f_pre = pool.submit(_stream_generate_timings, server.url, pre_prompt, 2)
                    _, dec_tpot, dec_max_itl, _ = f_dec.result(timeout=30)
                    pre_ttft, _, _, _ = f_pre.result(timeout=30)
                results[str(enabled).lower()] = {
                    "concurrent_decode_tpot_ms": round(dec_tpot, 2) if dec_tpot else None,
                    "concurrent_decode_max_itl_ms": round(dec_max_itl, 2) if dec_max_itl else None,
                    "concurrent_prefill_ttft_ms": round(pre_ttft, 2) if pre_ttft else None,
                }
            mixed_probe = results
        except Exception as exc:
            mixed_probe = {"error": str(exc)}
        finally:
            try:
                server.switch(initial_config)
            except Exception:
                pass

    try:
        with server.http("/flush_cache", {}) as res:
            res.read()
    except Exception:
        pass

    tp_size = int(info.get("tp_size") or 1)
    dp_size = int(info.get("dp_size") or 1)
    gpu_count = tp_size * dp_size
    gpu_hw = _probe_gpu_hardware()

    profile = {
        "model": info.get("served_model_name") or info.get("model_path"),
        "dtype": info.get("dtype"),
        "tp_size": tp_size,
        "dp_size": dp_size,
        "gpu_count": gpu_count,
        "is_single_gpu": gpu_count == 1,
        "attention_backend": info.get("attention_backend"),
        "cuda_graph_decode_enabled": cg_decode,
        "cuda_graph_prefill_enabled": cg_prefill,
        "context_length": context_len,
        "kv_pool_tokens": kv_pool_tokens,
        "startup_max_running": startup_max_running,
        "startup_chunked_prefill_size": startup_chunk,
        "startup_max_prefill_tokens": startup_max_prefill,
        "isolated_tpot_ms": isolated_tpot_ms,
        "prefill_ms_by_tokens": prefill_ms_by_tokens,
        "mixed_chunk_probe": mixed_probe,
    }
    profile.update(gpu_hw)
    return profile


def enrich_context(obs, hardware_profile=None, memory_store=None):
    """Attach hardware_profile, dimensionless derived_ratios, and optional memory_bundle."""
    ctx = dict(obs)
    hw = dict(hardware_profile) if hardware_profile else {}
    if hw:
        ctx["hardware_profile"] = hw

    e = ctx.get("E") or {}
    phi = ctx.get("W_6d")
    slo_ms = ctx.get("slo_ms")
    current = ctx.get("current") or {}
    actions = ctx.get("actions") or ACTIONS
    startup = ctx.get("startup") or {}

    ratios = {}
    if phi and len(phi) >= 2:
        ratios["arrival_rps"] = round(math.exp(phi[0]), 3)
        ratios["mean_prompt_tokens"] = round(math.exp(phi[1]), 1)

    iso_tpot = hw.get("isolated_tpot_ms")
    if iso_tpot and e.get("tpot_ms") is not None and iso_tpot > 0:
        ratios["tpot_ratio"] = round(e["tpot_ms"] / iso_tpot, 3)

    if slo_ms and e.get("itl_p99") is not None and slo_ms > 0:
        ratios["itl_to_slo"] = round(e["itl_p99"] / slo_ms, 3)

    neighbors = {}
    for knob in ("chunked_prefill_size", "max_prefill_tokens", "max_running_requests"):
        if knob in current and knob in actions:
            neighbors[knob] = _neighbors_for_knob(
                actions[knob], current[knob], startup.get(knob)
            )
    ratios["rung_neighbors"] = neighbors

    cur_chunk = current.get("chunked_prefill_size")
    mean_prompt = ratios.get("mean_prompt_tokens")
    if cur_chunk and mean_prompt:
        ratios["chunk_splits_current"] = round(mean_prompt / cur_chunk, 2)
        next_down = neighbors.get("chunked_prefill_size", {}).get("down")
        if next_down:
            ratios["chunk_splits_next_down"] = round(mean_prompt / next_down, 2)

    prefill_map = hw.get("prefill_ms_by_tokens") or {}
    prefill_budget_ms = None
    if slo_ms and slo_ms > 0:
        decode_headroom_ms = (
            min(0.55 * slo_ms, max(0.15 * slo_ms, 4.0 * float(iso_tpot)))
            if (iso_tpot and iso_tpot > 0)
            else 0.15 * slo_ms
        )
        prefill_budget_ms = max(0.30 * slo_ms, slo_ms - decode_headroom_ms)
        ratios["prefill_step_budget_ms"] = round(prefill_budget_ms, 2)
    if cur_chunk is not None and str(cur_chunk) in prefill_map:
        p_ms = prefill_map[str(cur_chunk)]
        ratios["current_chunk_prefill_ms"] = p_ms
        if slo_ms and slo_ms > 0:
            ratios["current_chunk_prefill_to_slo"] = round(p_ms / slo_ms, 3)
            ratios["current_chunk_below_slo"] = bool(p_ms <= prefill_budget_ms)
        next_down = neighbors.get("chunked_prefill_size", {}).get("down")
        if next_down is not None and str(next_down) in prefill_map and p_ms > 0:
            down_ms = prefill_map[str(next_down)]
            ratios["next_down_prefill_ms"] = down_ms
            ratios["chunk_down_saving_pct"] = round((p_ms - down_ms) / p_ms, 3)
    if prefill_map and prefill_budget_ms is not None:
        allowed_chunks = neighbors.get("chunked_prefill_size", {}).get("allowed") or []
        feasible = [
            (int(ch), float(prefill_map[str(ch)]))
            for ch in allowed_chunks
            if str(ch) in prefill_map and float(prefill_map[str(ch)]) <= prefill_budget_ms
        ]
        if feasible:
            best_ch, best_ms = max(feasible, key=lambda kv: kv[0])
            ratios["hardware_target_chunk"] = best_ch
            ratios["hardware_target_prefill_ms"] = round(best_ms, 2)
        elif allowed_chunks:
            min_ch = min(allowed_chunks)
            if str(min_ch) in prefill_map:
                ratios["hardware_target_chunk"] = int(min_ch)
                ratios["hardware_target_prefill_ms"] = round(float(prefill_map[str(min_ch)]), 2)

    cur_max_run = current.get("max_running_requests")
    if cur_max_run and e.get("running") is not None and cur_max_run > 0:
        ratios["running_utilization"] = round(e["running"] / cur_max_run, 3)
        run_rungs = neighbors.get("max_running_requests", {}).get("allowed") or []
        obs_run = e["running"]
        binding_down = max((r for r in run_rungs if r < obs_run and r < cur_max_run), default=None)
        if binding_down is None:
            binding_down = neighbors.get("max_running_requests", {}).get("down")
        ratios["effective_max_running_down"] = binding_down

    ctx["derived_ratios"] = ratios
    ctx["guard_limits_pct"] = {k: round(v * 100.0, 2) for k, v in ALPHA.items()}
    if memory_store is not None:
        bundle = memory_store.load_context_bundle(phi)
        if bundle:
            ctx["memory_bundle"] = bundle
    return ctx


class History:
    def __init__(self, root, state_dir=None, *, mode):
        self.mode = mode
        self.path = root / "history.jsonl"
        self.path.touch(exist_ok=True)
        self.blacklist = root / "blacklist.jsonl"
        self.blacklist.touch(exist_ok=True)
        state = state_dir / mode if state_dir is not None else root
        state.mkdir(parents=True, exist_ok=True)
        self.shared_history = state / "history.jsonl"
        self.shared_blacklist = state / "blacklist.jsonl"
        self.rows = [
            r for r in self.read(self.shared_history) if r.get("agent_mode") == mode
        ]

    @staticmethod
    def read(path):
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)

    @property
    def blocked(self):
        return [
            r["config"]
            for r in self.read(self.shared_blacklist)
            if r.get("agent_mode") == self.mode
        ]

    def nearest(self, phi, slo, k=5):
        return sorted(
            (r for r in reversed(self.rows) if r["slo_profile"] == slo),
            key=lambda r: hypot(*shift(phi, r["W_6d"])),
        )[:k]

    def block(self, c, reason):
        if c not in self.blocked:
            for path in {self.blacklist, self.shared_blacklist}:
                append(path, dict(config=c, reason=reason, agent_mode=self.mode))

    def record(self, row):
        row = dict(row, agent_mode=self.mode)
        for path in {self.path, self.shared_history}:
            append(path, row)
        self.rows.append(row)


def effects(old, new, predicted):
    delta = {
        k: new[k] - old[k]
        for k in METRICS
        if old.get(k) is not None and new.get(k) is not None
    }
    matches = {}
    for k, direction in predicted.items():
        if k not in delta:
            matches[k] = None
            continue
        absolute = {"cache_hit_rate": 0.01, "waiting": 0.2}.get(k, 0)
        tolerance = max(0.05 * abs(old[k]), absolute)
        actual = (
            "up"
            if delta[k] > tolerance
            else "down" if delta[k] < -tolerance else "flat"
        )
        matches[k] = actual in direction.split("_or_")
    return (
        delta,
        matches,
        (
            all(v is True for v in matches.values())
            if matches and None not in matches.values()
            else None
        ),
    )


class Agent:
    """Hardware-decoupled online tuning agent (SYSTEM_V3 + probe + free-form memory)."""

    def __init__(
        self,
        mode,
        model=None,
        *,
        system=SYSTEM_V3,
        on_call=None,
        read_timeout=45,
        hardware_profile=None,
        memory_store=None,
    ):
        self.system = system
        self.on_call = on_call
        config = configparser.ConfigParser(interpolation=None)
        if mode != "mock":
            config.read(
                Path.home() / ".config/sglang-online-tuner/openai.ini", encoding="utf-8"
            )
        self.api_key = os.getenv("OPENAI_API_KEY") or config.get(
            "openai", "OPENAI_API_KEY", fallback=""
        )
        self.base_url = (
            os.getenv("OPENAI_BASE_URL")
            or config.get("openai", "OPENAI_BASE_URL", fallback="")
            or "https://api.openai.com/v1"
        )
        self.mode = mode or ("gpt" if self.api_key else "mock")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-6.2-sol")
        self.read_timeout = read_timeout
        self.hardware_profile = dict(hardware_profile) if hardware_profile else None
        self.memory_store = memory_store
        self.prompt_version = "v3"

    def set_hardware_profile(self, hardware_profile):
        self.hardware_profile = dict(hardware_profile) if hardware_profile else None

    def set_memory_store(self, memory_store):
        self.memory_store = memory_store

    def enrich_context(self, obs):
        return enrich_context(obs, self.hardware_profile, self.memory_store)

    def propose_online(self, obs, check_engine):
        if self.mode == "mock":
            return self.propose(obs)
        import requests

        for attempt_idx, delay in enumerate((2, 5, 10, None), start=1):
            try:
                return self._online_attempt(obs, check_engine)
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else 0
                # Do NOT retry permanent auth/quota errors (401/403); only transient transport/429/5xx.
                transient = (
                    isinstance(exc, (requests.Timeout, requests.ConnectionError))
                    or status == 429
                    or 500 <= status < 600
                )
                if delay is None or not transient:
                    raise
                print(
                    f"[AGENT-v3:{self.model}] transient error (retry {attempt_idx}/3 in {delay}s): {exc}",
                    flush=True,
                )
            deadline = time.monotonic() + delay
            while (remaining := deadline - time.monotonic()) > 0:
                check_engine()
                time.sleep(min(remaining, 0.1))
            check_engine()

    def _online_attempt(self, obs, check_engine):
        # The engine watchdog remains interruptible during the external HTTP call.
        result = Future()

        def worker():
            try:
                result.set_result(self.propose(obs))
            except Exception as exc:
                result.set_exception(exc)

        threading.Thread(target=worker, daemon=True).start()
        while not wait([result], timeout=0.1).done:
            check_engine()
        check_engine()
        return result.result()

    def propose(self, obs):
        enriched = self.enrich_context(obs)
        if self.mode == "mock":
            hot = enriched["W_6d"][4] > 0.30
            actions = enriched.get("actions") or ACTIONS
            startup = enriched.get("startup") or {}

            def pick(knob, preferred):
                allowed = sorted(v for v in actions[knob] if knob not in startup or v <= startup[knob])
                if not allowed:
                    return enriched["current"][knob]
                return min(allowed, key=lambda v: abs(v - preferred))

            cur = enriched["current"]
            cfg = dict(
                schedule_policy="lpm" if hot else "spf",
                chunked_prefill_size=pick("chunked_prefill_size", 2048 if hot else 1024),
                max_prefill_tokens=pick("max_prefill_tokens", 8192 if hot else 16384),
                max_running_requests=pick("max_running_requests", 16 if hot else 2048),
                enable_mixed_chunk=True,
                radix_eviction_policy="lfu" if hot else "lru",
            )
            if cfg["chunked_prefill_size"] > cfg["max_prefill_tokens"]:
                cfg["chunked_prefill_size"] = min(
                    v for v in actions["chunked_prefill_size"] if v <= cfg["max_prefill_tokens"]
                )
            attempted = [r["tried_cfg"] for r in enriched.get("reflection", [])]
            options = [
                c
                for c in (
                    cfg,
                    cfg | {"chunked_prefill_size": pick("chunked_prefill_size", 512)},
                    cfg | {"schedule_policy": "hrrn"},
                    cfg | {"schedule_policy": "lpm"},
                    cur | {"schedule_policy": "hrrn"},
                    cur | {"schedule_policy": "lpm"},
                    cur | {"schedule_policy": "spf"},
                )
                if c != cur and c not in attempted
            ]
            # Deduplicate preserving order
            uniq = []
            for c in options:
                if c not in uniq:
                    uniq.append(c)
            number = len(enriched.get("rejection_feedback", []))
            if number >= len(uniq):
                raise ValueError("mock candidate list exhausted")
            cfg = uniq[number]
            return dict(
                bottleneck_diagnosis=(
                    "Hot prefix capacity competition"
                    if hot
                    else "Prefill interrupts decode"
                ),
                candidate_config=cfg,
                predicted_effects={
                    "itl_p99": "down",
                    ("cache_hit_rate" if hot else "j2"): (
                        "up" if hot else "flat_or_up"
                    ),
                },
                rationale="Limit prefill work; protect recurring prefixes when present.",
            )

        import requests

        url = self.base_url.rstrip("/") + "/chat/completions"
        tok_pct = ALPHA["token"] * 100.0
        tok_label = f"{tok_pct:g}%"
        sys_prompt = self.system.replace(
            "<= 1% token intervals above `slo_ms`",
            f"<= {tok_label} token intervals above `slo_ms`",
        )
        payload = dict(
            model=self.model,
            messages=[
                dict(role="system", content=sys_prompt),
                dict(role="user", content=json.dumps(enriched)),
            ],
            response_format={"type": "json_object"},
        )
        if "api.deepseek.com" in self.base_url:
            payload["thinking"] = {"type": "disabled"}
            payload["temperature"] = 0

        start = time.monotonic()
        record = dict(
            model=self.model, status=None, prompt_tokens=None, completion_tokens=None
        )
        try:
            response = requests.post(
                url,
                json=payload,
                headers={"Authorization": "Bearer " + self.api_key},
                timeout=(15, self.read_timeout),
                allow_redirects=False,
            )
            record["status"] = response.status_code
            response.raise_for_status()
            data = response.json()
            usage = data.get("usage") or {}
            for key in ("prompt_tokens", "completion_tokens"):
                record[key] = usage.get(key)
            text = data["choices"][0]["message"]["content"].strip()
            if text.startswith("```"):
                lines = text.splitlines()
                text = "\n".join(
                    lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                ).strip()
            print(
                f"[AGENT-v3:{self.model}] responded in {time.monotonic() - start:.1f}s",
                flush=True,
            )
            return json.loads(text)
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            if self.on_call:
                self.on_call(dict(record, latency_ms=1000 * (time.monotonic() - start)))
