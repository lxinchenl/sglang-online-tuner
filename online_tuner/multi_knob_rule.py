"""Multi-knob fast-path switching controller for SGLang's 6 runtime scheduling knobs.

Operates strictly on online telemetry (no trace peeking, 0 LLM calls) using three
orthogonal control axes updated atomically via /schedule_policy_switch:
  1. Waiting-queue policy (hrrn / spf / lpm) gated on real queuing
  2. Decode protection vs. backlog drain (enable_mixed_chunk, chunked_prefill_size, max_prefill_tokens)
  3. Concurrency & KV cache protection (max_running_requests, radix_eviction_policy)
Plus hardware-jitter freeze, fast-enter/slow-exit hysteresis, min dwell, and queue/ITL rollback.
"""

from collections import deque
import json
import statistics

from .agent import ACTIONS, append
from .observation import q
from .traffic import Horizon


class MultiKnobRuleController:
    def __init__(
        self,
        io,
        initial,
        root,
        *,
        eval_interval=5.0,
        window_seconds=25.0,
        min_dwell=20.0,
        slo_ms=60.0,
        enable_rollback=True,
    ):
        self.io = io
        self.current = dict(initial)
        self.root = root
        self.eval_interval = eval_interval
        self.window_seconds = window_seconds
        self.min_dwell = min_dwell
        self.slo_ms = slo_ms
        self.enable_rollback = bool(enable_rollback)

        self.last_switch_at = 0.0
        self.last_switch_before = None
        self.last_switch_metrics = None
        self.last_switch_was_rollback = False
        self.cooldown_until = {}  # policy/knob key -> timestamp

        # Hysteresis streak counters
        self.streaks = {
            "lpm": 0,
            "lpm_exit": 0,
            "spf": 0,
            "heavy_sat": 0,
            "quiet": 0,
            "itl_high": 0,
            "itl_severe": 0,
            "itl_low": 0,
            "scale_up": 0,
            "scale_down": 0,
            "lfu": 0,
            "lru": 0,
        }
        self.baseline_itl50 = deque(maxlen=24)

    def log(self, event, **fields):
        append(self.root / "events.jsonl", dict(t=self.io.now(), event=event, **fields))
        if event in ("initial", "switch", "rollback", "frozen_hw_jitter"):
            brief = {k: fields[k] for k in ("reason", "config", "metrics") if k in fields}
            print(f"[t={self.io.now():6.1f}s] {event}: {json.dumps(brief, ensure_ascii=False)}", flush=True)

    def _window_metrics(self, start, end):
        self.io.lifecycle()
        obs = self.io.obs
        samples = [s for s in obs.samples if start <= s["t"] <= end]
        if len(samples) < 3:
            return None
        prior = next((s for s in reversed(obs.samples) if s["t"] <= start), samples[0])
        latest = samples[-1]
        span = max(1e-6, latest["t"] - prior["t"])

        waiting_vals = [s["waiting"] for s in samples]
        running_vals = [s["running"] for s in samples]
        kv_vals = [s["kv"] for s in samples]
        running_limit = max(1, self.current["max_running_requests"])

        waiting_fraction = sum(1 for w in waiting_vals if w > 0) / len(waiting_vals)
        waiting_max = max(waiting_vals)
        running_peak = max(running_vals)
        sat_fraction = sum(1 for r in running_vals if r >= running_limit) / len(running_vals)
        kv_peak_pct = 100.0 * max(kv_vals)

        hit_d = max(0.0, latest["hit"] - prior["hit"])
        miss_d = max(0.0, latest["miss"] - prior["miss"])
        cache_hit_pct = 100.0 * hit_d / (hit_d + miss_d) if (hit_d + miss_d) > 0 else 0.0
        retract_d = max(0.0, latest["retract"] - prior["retract"])
        evict_d = max(0.0, latest["evictions"] - prior["evictions"])

        # Online client-observed arrival & token metrics within [start, end]
        reqs = list(obs.requests.values())
        cohort = [r for r in reqs if start <= r.start < end]
        arrivals = len(cohort)
        arrival_rps = arrivals / (end - start)
        mean_prompt = statistics.fmean(r.length for r in cohort) if cohort else 0.0

        # Real-time ITL intervals whose second token landed in [start, end]
        itls_ms = []
        for r in reqs:
            times = r.times
            if len(times) < 2 or times[-1] < start:
                continue
            for a, b in zip(times, times[1:]):
                if start <= b <= end:
                    itls_ms.append((b - a) * 1000.0)
        itl_p50 = q(itls_ms, 0.50) if itls_ms else None
        itl_p95 = q(itls_ms, 0.95) if itls_ms else None
        itl_breach_pct = (
            100.0 * sum(1 for x in itls_ms if x > self.slo_ms) / len(itls_ms)
            if itls_ms
            else 0.0
        )

        # Real-time TTFT & proxy queue wait for requests that received first token in [start, end]
        ttfts_ms = []
        for r in reqs:
            if r.times and start <= r.times[0] <= end:
                ttfts_ms.append((r.times[0] - r.start) * 1000.0)
        ttft_p95 = q(ttfts_ms, 0.95) if ttfts_ms else None

        return {
            "samples": len(samples),
            "span_s": round(span, 2),
            "arrivals": arrivals,
            "arrival_rps": round(arrival_rps, 3),
            "mean_prompt_tokens": round(mean_prompt, 1),
            "waiting_fraction": round(waiting_fraction, 3),
            "waiting_max": int(waiting_max),
            "running_peak": int(running_peak),
            "running_saturation_fraction": round(sat_fraction, 3),
            "kv_peak_pct": round(kv_peak_pct, 2),
            "cache_hit_pct": round(cache_hit_pct, 2),
            "retract_delta": retract_d,
            "eviction_delta": evict_d,
            "itl_p50_ms": round(itl_p50, 2) if itl_p50 is not None else None,
            "itl_p95_ms": round(itl_p95, 2) if itl_p95 is not None else None,
            "itl_breach_pct": round(itl_breach_pct, 2),
            "ttft_p95_ms": round(ttft_p95, 2) if ttft_p95 is not None else None,
        }

    def _bump(self, name, cond):
        self.streaks[name] = self.streaks[name] + 1 if cond else 0
        return self.streaks[name]

    def _check_hw_jitter(self, m):
        itl50 = m["itl_p50_ms"]
        if itl50 is None:
            return False
        if m["waiting_fraction"] == 0 and m["running_peak"] <= 2 and m["arrivals"] >= 2:
            if len(self.baseline_itl50) >= 4:
                base = statistics.median(self.baseline_itl50)
                if itl50 > 1.35 * base:
                    return True
            self.baseline_itl50.append(itl50)
        elif len(self.baseline_itl50) >= 4:
            base = statistics.median(self.baseline_itl50)
            if itl50 > 1.35 * base and m["waiting_fraction"] <= 0.05 and m["running_peak"] <= 2:
                return True
        return False

    def _check_rollback(self, now, m):
        if self.last_switch_before is None or self.last_switch_was_rollback:
            return None
        elapsed = now - self.last_switch_at
        if not (25.0 <= elapsed <= 60.0):
            return None
        ref = self.last_switch_metrics
        if not ref:
            return None
        if m["arrival_rps"] > max(1.25 * ref["arrival_rps"], ref["arrival_rps"] + 0.15):
            return None
        # Only roll back on real queue or ITL regression, never empty-queue TTFT noise.
        queue_regressed = (
            (m["waiting_fraction"] >= max(ref["waiting_fraction"] + 0.20, 0.25))
            and m["waiting_max"] >= max(ref["waiting_max"] + 2, 3)
        )
        itl_regressed = (
            m["itl_p95_ms"] is not None
            and ref["itl_p95_ms"] is not None
            and m["itl_p95_ms"] > max(self.slo_ms * 1.4, ref["itl_p95_ms"] * 1.35)
            and m["itl_breach_pct"] > ref["itl_breach_pct"] + 2.0
        )
        if queue_regressed or itl_regressed:
            why = "queue_regression" if queue_regressed else "itl_regression"
            return self.last_switch_before, f"rollback:{why}"
        return None

    def propose(self, now, m):
        # 1. Hardware jitter guard
        if self._check_hw_jitter(m):
            return None, "frozen_hw_jitter"

        # 2. Rollback guard (bypasses min dwell)
        if self.enable_rollback:
            rb = self._check_rollback(now, m)
            if rb is not None:
                return rb[0], rb[1]

        # 3. Compute streaks across all 3 orthogonal axes
        has_queue = m["waiting_max"] >= 1 or m["waiting_fraction"] >= 0.05
        sharp_queue = m["waiting_max"] >= 2 or m["waiting_fraction"] >= 0.20
        lpm_s = self._bump("lpm", m["cache_hit_pct"] >= 10.0 and has_queue)
        lpm_exit_s = self._bump("lpm_exit", m["cache_hit_pct"] < 6.0)
        spf_s = self._bump(
            "spf",
            has_queue and m["cache_hit_pct"] < 10.0 and m["mean_prompt_tokens"] >= 250 and m["running_saturation_fraction"] < 0.65,
        )
        heavy_sat_s = self._bump("heavy_sat", m["running_saturation_fraction"] >= 0.65)
        quiet_s = self._bump("quiet", m["waiting_fraction"] < 0.03 and m["waiting_max"] == 0 and m["cache_hit_pct"] < 8.0)

        itl95 = m["itl_p95_ms"] or 0.0
        slo = float(self.slo_ms or 100.0)
        itl_high_s = self._bump("itl_high", itl95 > 0.90 * slo or m["itl_breach_pct"] >= 1.5)
        itl_severe_s = self._bump("itl_severe", itl95 > 1.20 * slo or m["itl_breach_pct"] >= 3.5)
        itl_low_s = self._bump("itl_low", itl95 > 0 and itl95 < 0.65 * slo and m["itl_breach_pct"] < 0.5)

        scale_up_s = self._bump(
            "scale_up",
            m["waiting_fraction"] >= 0.15 and m["kv_peak_pct"] < 85.0 and itl95 <= 0.95 * slo and m["retract_delta"] == 0,
        )
        scale_down_s = self._bump(
            "scale_down",
            m["retract_delta"] >= 2
            or (m["kv_peak_pct"] >= 97.0 and m["retract_delta"] > 0),
        )
        lfu_s = self._bump("lfu", m["cache_hit_pct"] >= 12.0 and m["eviction_delta"] > 0)
        lru_s = self._bump("lru", m["cache_hit_pct"] < 6.0)

        # Min dwell gate for normal transitions
        if self.last_switch_at > 0 and (now - self.last_switch_at) < self.min_dwell:
            return None, "kept_min_dwell"

        target = dict(self.current)
        reasons = []
        limits = self.io.server.limits
        chunk_rungs = sorted(v for v in ACTIONS["chunked_prefill_size"] if v <= limits["chunked_prefill_size"]) or [target["chunked_prefill_size"]]
        prefill_rungs = sorted(v for v in ACTIONS["max_prefill_tokens"] if v <= limits["max_prefill_tokens"]) or [target["max_prefill_tokens"]]
        run_rungs = sorted(v for v in ACTIONS["max_running_requests"] if v <= limits["max_running_requests"]) or [target["max_running_requests"]]

        def _step_rung(rungs, cur, delta):
            idx = min(range(len(rungs)), key=lambda i: abs(rungs[i] - cur))
            return rungs[max(0, min(len(rungs) - 1, idx + delta))]

        # --- Axis 1: Waiting-queue policy (gated on real queuing) ---
        cur_pol = target["schedule_policy"]
        if lpm_s >= 2 and now >= self.cooldown_until.get("pol:lpm", 0):
            if cur_pol != "lpm":
                target["schedule_policy"] = "lpm"
                reasons.append("A1:lpm(high_hit+queue)")
        elif cur_pol == "lpm" and lpm_exit_s >= 2:
            target["schedule_policy"] = "hrrn"
            reasons.append("A1:exit_lpm->hrrn")
        elif heavy_sat_s >= 2:
            if cur_pol != "hrrn":
                target["schedule_policy"] = "hrrn"
                reasons.append("A1:hrrn(heavy_sat)")
        elif (sharp_queue and spf_s >= 1 or spf_s >= 2) and now >= self.cooldown_until.get("pol:spf", 0):
            if cur_pol != "spf":
                target["schedule_policy"] = "spf"
                reasons.append("A1:spf(queue_burst)")
        elif quiet_s >= 3 and cur_pol in ("spf", "lpm"):
            target["schedule_policy"] = "hrrn"
            reasons.append("A1:steady->hrrn")

        # --- Axis 2: Decode protection vs backlog drain (stepped along active ACTIONS rungs) ---
        if itl_high_s >= 2 and not target["enable_mixed_chunk"]:
            target["enable_mixed_chunk"] = True
            reasons.append("A2:decode_protect(mixed=True)")
        elif (itl_severe_s >= 2 or itl_high_s >= 3) and target["chunked_prefill_size"] > chunk_rungs[0]:
            nxt_c = _step_rung(chunk_rungs, target["chunked_prefill_size"], -1)
            if nxt_c != target["chunked_prefill_size"]:
                target["chunked_prefill_size"] = nxt_c
                target["enable_mixed_chunk"] = True
                reasons.append(f"A2:tighten_chunk({nxt_c})")
        elif itl_low_s >= 3 and m["waiting_max"] >= 3 and target["chunked_prefill_size"] < chunk_rungs[-1]:
            nxt_c = _step_rung(chunk_rungs, target["chunked_prefill_size"], +1)
            if nxt_c != target["chunked_prefill_size"]:
                target["chunked_prefill_size"] = nxt_c
                target["max_prefill_tokens"] = max(target["max_prefill_tokens"], nxt_c)
                if target["max_prefill_tokens"] not in prefill_rungs:
                    target["max_prefill_tokens"] = prefill_rungs[-1]
                reasons.append(f"A2:relax_chunk({nxt_c})")

        # --- Axis 3: Concurrency & KV eviction (stepped along active ACTIONS rungs) ---
        cur_run = target["max_running_requests"]
        if scale_down_s >= 1 and cur_run > run_rungs[0]:
            nxt_r = _step_rung(run_rungs, cur_run, -1)
            if nxt_r != cur_run:
                target["max_running_requests"] = nxt_r
                reasons.append(f"A3:tighten_concurrency({cur_run}->{nxt_r})")
        elif scale_up_s >= 2 and cur_run < run_rungs[-1]:
            nxt_r = _step_rung(run_rungs, cur_run, +1)
            if nxt_r != cur_run:
                target["max_running_requests"] = nxt_r
                reasons.append(f"A3:expand_concurrency({cur_run}->{nxt_r})")

        if lfu_s >= 2 and target["radix_eviction_policy"] != "lfu":
            target["radix_eviction_policy"] = "lfu"
            reasons.append("A3:eviction->lfu")
        elif lru_s >= 3 and target["radix_eviction_policy"] != "lru":
            target["radix_eviction_policy"] = "lru"
            reasons.append("A3:eviction->lru")

        if target == self.current:
            return None, "kept"
        return target, "; ".join(reasons)

    def run(self):
        next_tick = self.eval_interval
        while next_tick <= self.io.seconds:
            self.io.wait(next_tick)
            now = self.io.now()
            start = max(0.0, now - self.window_seconds)
            m = self._window_metrics(start, now)
            if m is None:
                self.log("insufficient_samples")
                next_tick += self.eval_interval
                continue
            target, reason = self.propose(now, m)
            if target is None:
                self.log(reason, config=self.current, metrics=m)
            else:
                is_rb = reason.startswith("rollback:")
                prev_cfg = dict(self.current)
                sent = self.io.now()
                resp = self.io.server.switch(target)
                ack = self.io.now()
                self.current = dict(target)
                self.last_switch_at = ack
                self.last_switch_before = prev_cfg
                self.last_switch_metrics = m
                self.last_switch_was_rollback = is_rb
                if is_rb:
                    if prev_cfg["schedule_policy"] != target["schedule_policy"]:
                        self.cooldown_until[f"pol:{prev_cfg['schedule_policy']}"] = ack + 120.0
                self.log(
                    "switch",
                    reason=reason,
                    rollback=is_rb,
                    before=prev_cfg,
                    config=target,
                    sent=sent,
                    ack=ack,
                    metrics=m,
                    response=resp,
                )
            next_tick += self.eval_interval
        self.io.wait(self.io.seconds)
