"""Adaptive multi-knob rule controller for SGLang's 6 runtime scheduling knobs.

Designed to work cleanly from both aggressive full-capacity starts
(e.g., fcfs / 512 / 4096 / 8 / True / lru) and conservative starts
(e.g., fcfs / 256 / 4096 / 4 / False / lru), with thresholds scaled
relative to ``slo_ms`` and server ``limits``.

Operates strictly on online telemetry (no trace peeking, 0 LLM calls) using
three orthogonal control axes updated atomically via /schedule_policy_switch:
  1. Waiting-queue policy (fcfs -> hrrn / spf / lpm), gated on real queuing
  2. Decode protection vs. backlog drain (enable_mixed_chunk, chunked_prefill_size,
     max_prefill_tokens) via stepwise rungs (e.g., 512 <-> 256 <-> 128)
  3. Concurrency & KV cache protection (max_running_requests via dual-path
     emergency/ITL scale-down and hysteresis scale-up; radix_eviction_policy)
Plus hardware-jitter freeze, min dwell, rollback, and per-axis rollback cooldown.
"""

from collections import deque
import json
import statistics

from .agent import append
from .observation import q


class RuleController:
    def __init__(
        self,
        io,
        initial,
        root,
        *,
        eval_interval=5.0,
        window_seconds=25.0,
        min_dwell=20.0,
        rollback_cooldown=120.0,
        slo_ms=60.0,
    ):
        self.io = io
        self.initial = dict(initial)
        self.current = dict(initial)
        self.root = root
        self.eval_interval = eval_interval
        self.window_seconds = window_seconds
        self.min_dwell = min_dwell
        self.rollback_cooldown = rollback_cooldown
        self.slo_ms = float(slo_ms)

        # SLO-scaled ITL thresholds (for slo_ms=60: 45 / 52.2 / 55.2 / 64.8 / 72.0 ms)
        self.itl_low_ms = 0.75 * self.slo_ms
        self.itl_scale_up_ms = 0.87 * self.slo_ms
        self.itl_high_ms = 0.92 * self.slo_ms
        self.itl_scale_down_ms = 1.08 * self.slo_ms
        self.itl_severe_ms = 1.20 * self.slo_ms

        self.last_switch_at = 0.0
        self.last_switch_before = None
        self.last_switch_metrics = None
        self.last_switch_was_rollback = False
        self.cooldown_until = {}  # e.g. "pol:spf", "chunk:256", "run:6" -> timestamp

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
            "scale_down_hard": 0,
            "scale_down_itl": 0,
            "lfu": 0,
            "lru": 0,
        }
        self.baseline_itl50 = deque(maxlen=24)

    def _chunk_ladder(self, limits):
        """Return ordered (chunked_prefill_size, max_prefill_tokens) rungs.

        For initial=512 and limits=(1024, 4096), yields:
          [(128, 1024), (256, 2048), (512, 4096)]
        """
        lim_chunk = int(limits["chunked_prefill_size"])
        lim_prefill = int(limits["max_prefill_tokens"])
        top_chunk = min(lim_chunk, max(512, int(self.initial["chunked_prefill_size"])))
        rungs = []
        c = top_chunk
        while len(rungs) < 3 and c >= 128:
            rungs.append(c)
            c //= 2
        if not rungs:
            rungs = [lim_chunk]
        cur_chunk = int(self.current["chunked_prefill_size"])
        if cur_chunk <= lim_chunk and cur_chunk not in rungs:
            rungs.append(cur_chunk)
        rungs = sorted(set(rungs))
        return [(chunk, min(chunk * 8, lim_prefill)) for chunk in rungs]

    def _run_ladder(self, limits):
        """Return ordered max_running_requests rungs.

        For limits.max_running_requests=8, yields [4, 6, 8].
        """
        run_max = int(limits["max_running_requests"])
        run_min = max(2, int(round(run_max * 0.50)))
        run_mid = max(run_min, int(round(run_max * 0.75)))
        rungs = {run_min, run_mid, run_max}
        cur_run = int(self.current["max_running_requests"])
        if cur_run <= run_max:
            rungs.add(cur_run)
        return sorted(rungs)

    def _cooldown_ok(self, key, now):
        return now >= self.cooldown_until.get(key, 0.0)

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

        reqs = list(obs.requests.values())
        cohort = [r for r in reqs if start <= r.start < end]
        arrivals = len(cohort)
        arrival_rps = arrivals / (end - start)
        mean_prompt = statistics.fmean(r.length for r in cohort) if cohort else 0.0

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
        queue_regressed = (
            m["waiting_fraction"] >= max(ref["waiting_fraction"] + 0.20, 0.25)
            and m["waiting_max"] >= max(ref["waiting_max"] + 2, 3)
        )
        itl_regressed = (
            m["itl_p95_ms"] is not None
            and ref["itl_p95_ms"] is not None
            and m["itl_p95_ms"] > max(self.slo_ms * 1.40, ref["itl_p95_ms"] * 1.35)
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
        rb = self._check_rollback(now, m)
        if rb is not None:
            return rb[0], rb[1]

        limits = self.io.server.limits
        chunk_ladder = self._chunk_ladder(limits)
        run_ladder = self._run_ladder(limits)
        run_min = run_ladder[0]
        run_mid = run_ladder[len(run_ladder) // 2]
        run_max = run_ladder[-1]
        cur_run = int(self.current["max_running_requests"])

        backlog_wait = max(3, int(0.40 * cur_run))
        heavy_sat_thresh = 0.50 if cur_run >= run_max else 0.65

        # 3. Compute streaks across all 3 orthogonal axes
        has_queue = m["waiting_max"] >= 1 or m["waiting_fraction"] >= 0.05
        sharp_queue = m["waiting_max"] >= 2 or m["waiting_fraction"] >= 0.20
        lpm_s = self._bump("lpm", m["cache_hit_pct"] >= 10.0 and has_queue)
        lpm_exit_s = self._bump("lpm_exit", m["cache_hit_pct"] < 6.0)
        spf_s = self._bump(
            "spf",
            has_queue
            and m["cache_hit_pct"] < 10.0
            and m["mean_prompt_tokens"] >= 250
            and m["running_saturation_fraction"] < heavy_sat_thresh,
        )
        heavy_sat_s = self._bump(
            "heavy_sat",
            m["running_saturation_fraction"] >= heavy_sat_thresh
            or m["waiting_max"] >= max(4, run_min),
        )
        quiet_s = self._bump(
            "quiet",
            m["waiting_fraction"] < 0.03 and m["waiting_max"] == 0 and m["cache_hit_pct"] < 8.0,
        )

        itl95 = m["itl_p95_ms"] or 0.0
        itl_high_s = self._bump(
            "itl_high",
            itl95 > self.itl_high_ms or m["itl_breach_pct"] >= 2.0,
        )
        itl_severe_s = self._bump(
            "itl_severe",
            itl95 > self.itl_severe_ms or m["itl_breach_pct"] >= 8.0,
        )
        itl_low_s = self._bump(
            "itl_low",
            itl95 > 0 and itl95 < self.itl_low_ms and m["itl_breach_pct"] < 1.0,
        )

        scale_up_s = self._bump(
            "scale_up",
            m["waiting_fraction"] >= 0.15
            and m["kv_peak_pct"] < 70.0
            and itl95 <= self.itl_scale_up_ms
            and m["itl_breach_pct"] < 2.0,
        )
        scale_down_hard_s = self._bump(
            "scale_down_hard",
            m["kv_peak_pct"] >= 80.0 or m["retract_delta"] > 0,
        )
        scale_down_itl_s = self._bump(
            "scale_down_itl",
            m["running_peak"] >= run_mid
            and (itl95 > self.itl_scale_down_ms or m["itl_breach_pct"] >= 5.0),
        )

        lfu_s = self._bump("lfu", m["cache_hit_pct"] >= 12.0 and m["eviction_delta"] > 0)
        lru_s = self._bump("lru", m["cache_hit_pct"] < 6.0)

        # Min dwell gate for normal transitions (bypassed only on hard KV/retract pressure)
        if (
            self.last_switch_at > 0
            and (now - self.last_switch_at) < self.min_dwell
            and scale_down_hard_s == 0
        ):
            return None, "kept_min_dwell"

        target = dict(self.current)
        reasons = []

        # --- Axis 1: Waiting-queue policy (gated on real queuing) ---
        cur_pol = target["schedule_policy"]
        if lpm_s >= 2 and self._cooldown_ok("pol:lpm", now):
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
        elif (sharp_queue and spf_s >= 1 or spf_s >= 2) and self._cooldown_ok("pol:spf", now):
            if cur_pol != "spf":
                target["schedule_policy"] = "spf"
                reasons.append("A1:spf(queue_burst)")
        elif quiet_s >= 3 and cur_pol in ("spf", "lpm"):
            target["schedule_policy"] = "hrrn"
            reasons.append("A1:steady->hrrn")

        # --- Axis 2: Stepwise decode protection vs backlog drain ---
        cur_chunk = int(target["chunked_prefill_size"])
        chunk_vals = [c for c, _ in chunk_ladder]
        cur_idx = chunk_vals.index(cur_chunk) if cur_chunk in chunk_vals else len(chunk_ladder) - 1
        mid_idx = len(chunk_ladder) // 2
        top_idx = len(chunk_ladder) - 1
        chunk_tightened = False

        if m["waiting_max"] >= backlog_wait or m["waiting_fraction"] >= 0.35:
            top_chunk, top_prefill = chunk_ladder[top_idx]
            if self._cooldown_ok(f"chunk:{top_chunk}", now) and (
                target["chunked_prefill_size"],
                target["max_prefill_tokens"],
                target["enable_mixed_chunk"],
            ) != (top_chunk, top_prefill, True):
                target["chunked_prefill_size"] = top_chunk
                target["max_prefill_tokens"] = top_prefill
                target["enable_mixed_chunk"] = True
                reasons.append(f"A2:drain_backlog(mixed=True,chunk={top_chunk})")
        elif itl_severe_s >= 2 and m["waiting_fraction"] < 0.25:
            if not target["enable_mixed_chunk"]:
                mid_chunk, mid_prefill = chunk_ladder[mid_idx]
                target["enable_mixed_chunk"] = True
                if cur_idx > mid_idx and self._cooldown_ok(f"chunk:{mid_chunk}", now):
                    target["chunked_prefill_size"] = mid_chunk
                    target["max_prefill_tokens"] = mid_prefill
                chunk_tightened = True
                reasons.append(
                    f"A2:severe_enable_mixed(chunk={target['chunked_prefill_size']})"
                )
            elif cur_idx > 0:
                # Step down ONE rung at a time (e.g., 512->256, then 256->128)
                nxt_chunk, nxt_prefill = chunk_ladder[cur_idx - 1]
                if self._cooldown_ok(f"chunk:{nxt_chunk}", now):
                    target["chunked_prefill_size"] = nxt_chunk
                    target["max_prefill_tokens"] = nxt_prefill
                    chunk_tightened = True
                    reasons.append(f"A2:severe_tighten({cur_chunk}->{nxt_chunk}/{nxt_prefill})")
        elif itl_high_s >= 2:
            if not target["enable_mixed_chunk"]:
                mid_chunk, mid_prefill = chunk_ladder[mid_idx]
                target["enable_mixed_chunk"] = True
                if cur_idx > mid_idx and self._cooldown_ok(f"chunk:{mid_chunk}", now):
                    target["chunked_prefill_size"] = mid_chunk
                    target["max_prefill_tokens"] = mid_prefill
                chunk_tightened = True
                reasons.append(
                    f"A2:decode_protect(mixed=True,chunk={target['chunked_prefill_size']})"
                )
            elif cur_idx > mid_idx and m["waiting_fraction"] < 0.30:
                # Already mixed=True on aggressive chunk (e.g. 512): step down to mid rung (256)
                nxt_chunk, nxt_prefill = chunk_ladder[cur_idx - 1]
                if self._cooldown_ok(f"chunk:{nxt_chunk}", now):
                    target["chunked_prefill_size"] = nxt_chunk
                    target["max_prefill_tokens"] = nxt_prefill
                    chunk_tightened = True
                    reasons.append(f"A2:step_down_chunk({cur_chunk}->{nxt_chunk}/{nxt_prefill})")
        elif itl_low_s >= 3 and cur_idx < mid_idx:
            # Recover from tightest rung (128 -> 256) once ITL is comfortably low
            nxt_chunk, nxt_prefill = chunk_ladder[cur_idx + 1]
            if self._cooldown_ok(f"chunk:{nxt_chunk}", now):
                target["chunked_prefill_size"] = nxt_chunk
                target["max_prefill_tokens"] = nxt_prefill
                reasons.append(f"A2:relax_chunk({cur_chunk}->{nxt_chunk}/{nxt_prefill})")
        elif (
            itl_low_s >= 4
            and cur_idx < top_idx
            and (m["waiting_fraction"] >= 0.10 or m["mean_prompt_tokens"] >= 400)
        ):
            # Step back to top rung (256 -> 512) when ITL has clear headroom and prefill demand exists
            nxt_chunk, nxt_prefill = chunk_ladder[cur_idx + 1]
            if self._cooldown_ok(f"chunk:{nxt_chunk}", now):
                target["chunked_prefill_size"] = nxt_chunk
                target["max_prefill_tokens"] = nxt_prefill
                reasons.append(f"A2:restore_top_chunk({cur_chunk}->{nxt_chunk}/{nxt_prefill})")

        # --- Axis 3: Concurrency (dual-path down, hysteresis up) & KV eviction ---
        run_idx = run_ladder.index(cur_run)
        if scale_down_hard_s >= 1 and run_idx > 0:
            # Emergency KV / retract protection: bypasses cooldown and acts immediately
            nxt_run = run_ladder[run_idx - 1]
            target["max_running_requests"] = nxt_run
            reasons.append(f"A3:emergency_tighten({cur_run}->{nxt_run})")
        elif (
            scale_down_itl_s >= 2
            and run_idx > 0
            and not chunk_tightened
            and (cur_idx <= mid_idx or itl_severe_s >= 2)
        ):
            # Staged ITL protection: tighten chunk first, then trim concurrency if ITL persists
            nxt_run = run_ladder[run_idx - 1]
            if self._cooldown_ok(f"run:{nxt_run}", now):
                target["max_running_requests"] = nxt_run
                reasons.append(f"A3:itl_tighten({cur_run}->{nxt_run})")
        elif (
            (
                scale_up_s >= 2
                or (
                    m["waiting_max"] >= backlog_wait
                    and m["kv_peak_pct"] < 65.0
                    and itl95 <= self.itl_scale_up_ms
                    and m["itl_breach_pct"] < 2.0
                )
            )
            and run_idx < len(run_ladder) - 1
        ):
            nxt_run = run_ladder[run_idx + 1]
            if self._cooldown_ok(f"run:{nxt_run}", now):
                target["max_running_requests"] = nxt_run
                reasons.append(f"A3:expand_concurrency({cur_run}->{nxt_run})")

        if lfu_s >= 2 and target["radix_eviction_policy"] != "lfu":
            target["radix_eviction_policy"] = "lfu"
            reasons.append("A3:eviction->lfu")
        elif lru_s >= 3 and target["radix_eviction_policy"] != "lru":
            target["radix_eviction_policy"] = "lru"
            reasons.append("A3:eviction->lru")

        if target == self.current:
            return None, "kept"
        return target, "; ".join(reasons)

    def _record_rollback_cooldowns(self, prev_cfg, target, ack):
        until = ack + self.rollback_cooldown
        if prev_cfg["schedule_policy"] != target["schedule_policy"]:
            self.cooldown_until[f"pol:{prev_cfg['schedule_policy']}"] = until
        if prev_cfg["chunked_prefill_size"] != target["chunked_prefill_size"]:
            self.cooldown_until[f"chunk:{prev_cfg['chunked_prefill_size']}"] = until
        if prev_cfg["max_running_requests"] != target["max_running_requests"]:
            self.cooldown_until[f"run:{prev_cfg['max_running_requests']}"] = until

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
                    self._record_rollback_cooldowns(prev_cfg, target, ack)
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


MultiKnobRuleController = RuleController
