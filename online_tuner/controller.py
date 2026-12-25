"""External sequential controller. Request ingestion continues during all decisions."""

import json
import time
from math import exp, hypot, isfinite
from .agent import (
    ACTIONS,
    DIRECTIONS,
    METRICS,
    History,
    append,
    effects,
    probe_hardware_profile,
    validate,
)
from .deb import (
    ACCEPT,
    ALPHA,
    decide,
    has_severity_gain,
    j2_regressed,
    joint_slo_regressed,
    lower,
)
from .dream import DreamAgent, should_trigger_dream
from .memory import (
    MemoryStore,
    compute_hw_fingerprint,
    diff_config,
    summarize_view_facts,
)
from .observation import TRIGGER, VERIFY, cosine, shift
from .traffic import EngineError, Horizon


def comparable(a, b, theta=VERIFY):
    return a and b and hypot(*shift(a["phi"], b["phi"], theta)) < 1


def persistent_shift(previous, current):
    return (
        previous is not None
        and current is not None
        and min(hypot(*previous), hypot(*current)) >= 1
        and cosine(previous, current) >= 0.5
    )


def _safe_flags(score):
    return {m for m, (k, n) in score.counts.items() if n and lower(k, n) > ALPHA[m]}


STARVATION_PRONE_POLICIES = frozenset({"lpm", "spf", "lof"})


def _is_starvation_prone_switch(old, c):
    """Return True if candidate switches into a non-aging, starvation-prone queue policy."""
    return (
        c.get("schedule_policy") != old.get("schedule_policy")
        and c.get("schedule_policy") in STARVATION_PRONE_POLICIES
    )


def _action_signature(old, c):
    """Canonical hashable key representing the knob changes proposed from old -> c."""
    return tuple(sorted((k, c[k]) for k in c if c[k] != old.get(k)))


def _is_risky_capacity_cut(old, c):
    """Return True if candidate cuts concurrency/prefill capacity or disables mixed chunking."""
    return (
        c["max_running_requests"] < old["max_running_requests"]
        or c["chunked_prefill_size"] < old["chunked_prefill_size"]
        or c["max_prefill_tokens"] < old["max_prefill_tokens"]
        or (bool(old.get("enable_mixed_chunk")) and not bool(c.get("enable_mixed_chunk")))
    )


def post_commit_disaster(watch, v, slo, window_seconds=15):
    """Detect severe post-commit runaway queueing, starvation, or Joint SLO collapse."""
    if not watch or not v:
        return set()
    e = v["e"]
    bw = watch["baseline_waiting"]
    bj = watch["baseline_j2"]
    bjs = watch.get("baseline_joint_slo")
    cur_pol = watch["committed_cfg"].get("schedule_policy")
    w_slope = queue_slope(v, window_seconds)
    base_phi = watch.get("baseline_phi")
    arrival_ratio = (
        exp(v["phi"][0] - base_phi[0])
        if base_phi is not None and v.get("phi") is not None
        else 1.0
    )
    signals = set()
    if (
        cur_pol in STARVATION_PRONE_POLICIES
        and e["waiting"] > max(18.0, 2.5 * bw + 10.0)
        and (diverging(v) or w_slope > 0.35)
        and (e.get("ttft_p95") or 0.0) > max(10.0, 2.0 * max(1.0, bj))
    ):
        signals.add("post_commit_starvation")
    if (
        arrival_ratio < 1.8
        and e["waiting"] > max(22.0, 3.0 * bw + 12.0)
        and (diverging(v) or w_slope > 0.5)
        and e["j2"] > max(2.0 * bj, bj + 2.0)
    ):
        signals.add("post_commit_queue")
    if (
        arrival_ratio < 1.8
        and bjs is not None
        and v["score"].joint_slo is not None
        and v["score"].joint_slo < bjs - 0.15
        and e["j2"] > max(2.0 * bj, bj + 2.0)
        and e["waiting"] > max(12.0, 2.0 * bw + 6.0)
    ):
        signals.add("post_commit_joint_collapse")
    return signals


def diverging(v):
    e = v["e"]
    return e["waiting_last"] - e["waiting_first"] > max(4, 0.25 * e["waiting_first"])


def settled(base, v):
    return (
        not diverging(v)
        and v["e"]["waiting"] <= max(3, 1.5 * base["e"]["waiting"] + 1)
        and v["e"]["j2"] <= max(0.3, 1.5 * base["e"]["j2"])
    )


def recovered(base, v):
    return comparable(base, v, TRIGGER) and settled(base, v)


def after_snapshot(view):
    telemetry = view["e"] if view else {}
    counts = view["score"].counts if view else {}
    metrics = {
        k: telemetry.get(k)
        for k in (
            "itl_p99",
            "j2",
            "ttft_p50",
            "ttft_p95",
            "ttft_p99",
            "ttft_max",
            "cache_hit_rate",
            "retract",
            "waiting",
            "kv_usage",
        )
    }
    breaches = []
    for name, limit in ALPHA.items():
        hits, total = counts.get(name, (0, 0))
        metrics[f"{name}_breach_pct"] = 100 * hits / total if total else None
        if total and lower(hits, total) > limit:
            breaches.append(name)
    return dict(
        after_metrics=metrics,
        after_breaches=sorted(breaches),
        after_assessed=all(counts.get(m, (0, 0))[1] for m in ALPHA),
    )


def window_duration(view, default):
    parts = view.get("parts")
    return sum(b - a for a, b in parts) if parts else default


def queue_slope(view, default_seconds):
    e = view["e"]
    duration = window_duration(view, default_seconds)
    # The centers of the first and last thirds are two thirds of a window apart.
    return (e["waiting_last"] - e["waiting_first"]) / (2 / 3 * duration)


def disaster(base, v, slo, window_seconds=15):
    e = v["e"]
    b = base["e"]
    base_seconds = window_duration(base, 105)
    v_seconds = window_duration(v, window_seconds)
    base_slope = max(0.0, queue_slope(base, 105))
    v_slope = queue_slope(v, window_seconds)
    return {
        k
        for k, test in {
            "itl": (e["itl_p99"] or 0) > max(2 * slo, 1.5 * (b["itl_p99"] or 0)),
            "waiting": e["waiting"] > 10 and v_slope > max(0.5, 1.5 * base_slope),
            "retract": (e["retract"] or 0) / v_seconds
            > max(3 / 15, 3 * (b["retract"] or 0) / base_seconds),
        }.items()
        if test
    }


class Watchdog(Exception):
    def __init__(self, v, signals):
        self.view = v
        self.signals = frozenset(signals)
        super().__init__(", ".join(sorted(self.signals)))


class Controller:
    def __init__(
        self,
        io,
        agent,
        initial,
        root,
        entry=180,
        theta=TRIGGER,
        k=5,
        min_requests=2,
        state_dir=None,
        *,
        memory_dir=None,
        memory_store=None,
        memory_readonly=False,
        dream_agent=None,
        dream_every=4,
        hardware_profile=None,
        probe_mixed=False,
        trial_seconds=120,
        guard_window=120,
        max_attempts=3,
        watchdog=True,
        switchback=False,
        severe_drift_norm=2.0,
        non_degradation=True,
        j_degradation_tol=1.10,
        j_abs_tol=0.05,
        drift_j_max_ratio=1.25,
        drift_j_abs_tol=0.15,
        pre_switch_stale_norm=1.5,
        pre_switch_refresh=True,
        verify_rollback=True,
        post_commit_watchdog=True,
        action_cooldown_seconds=300,
        action_fail_limit=2,
        joint_max_drop=0.04,
        warmup_seconds=300,
    ):
        self.io = io
        self.agent = agent
        self.root = root
        self.current = initial
        self.history = History(root, state_dir, mode=agent.mode)
        self.entry = entry
        self.theta = theta
        self.k = k
        self.anchor = None
        self.prev_shift = None
        self.prev_flags = set()
        self.cool_until = 0
        self.hold_until = 0
        self.hold_baseline = None
        self.slo = io.obs.slo_ms
        self.last_switch = 0
        self.min_requests = min_requests
        self.last_safe = initial
        self.safe_configs = [initial]
        self.reason = None

        self.trial_seconds = int(trial_seconds)
        self.settle_seconds = 5 if self.trial_seconds <= 45 else 15
        self.guard_window = int(guard_window)
        self.max_attempts = int(max_attempts)
        self.verify_rollback = bool(verify_rollback)
        self.watchdog = bool(watchdog) if self.verify_rollback else False
        self.post_commit_watchdog = (
            bool(post_commit_watchdog) if (self.verify_rollback and self.watchdog) else False
        )
        self.action_cooldown_seconds = int(action_cooldown_seconds)
        self.action_fail_limit = int(action_fail_limit)
        self.joint_max_drop = float(joint_max_drop)
        self.action_failures = {}
        self.action_cooldowns = {}
        self.post_commit_watch = None
        self.post_commit_step = 15
        self.switchback = bool(switchback)
        self.severe_drift_norm = severe_drift_norm
        self.non_degradation = bool(non_degradation)
        self.j_degradation_tol = float(j_degradation_tol)
        self.j_abs_tol = float(j_abs_tol)
        self.drift_j_max_ratio = float(drift_j_max_ratio)
        self.drift_j_abs_tol = float(drift_j_abs_tol)
        self.pre_switch_stale_norm = (
            float(pre_switch_stale_norm) if pre_switch_stale_norm is not None else None
        )
        self.pre_switch_refresh = bool(pre_switch_refresh) if self.verify_rollback else False
        self.warmup_seconds = int(warmup_seconds)
        self.recovery_seconds = 15 if self.trial_seconds <= 45 else 30
        self.hold_duration = 180 if self.trial_seconds <= 45 else 900

        self.memory_dir = memory_dir
        self.memory_store = memory_store
        self.memory_readonly = memory_readonly
        self.dream_every = dream_every
        self.dream_agent = dream_agent
        self.hardware_profile = dict(hardware_profile) if hardware_profile else None
        self.probe_mixed = probe_mixed
        self._last_trial_meta = {}
        self._dream_threads = []

        if self.hardware_profile and hasattr(self.agent, "set_hardware_profile"):
            self.agent.set_hardware_profile(self.hardware_profile)
        if self.memory_store is None and self.memory_dir is not None and self.hardware_profile is not None:
            self.memory_store = MemoryStore(self.memory_dir, compute_hw_fingerprint(self.hardware_profile))
        if self.memory_store is not None and hasattr(self.agent, "set_memory_store"):
            self.agent.set_memory_store(self.memory_store)
        if self.dream_agent is None and self.memory_store is not None and self.dream_every > 0:
            self.dream_agent = DreamAgent(mode=agent.mode, model=getattr(agent, "model", None))

    def probe_hardware(self, *, info=None, candidate_chunks=None, probe_mixed=None):
        """Explore hardware/model baselines before traffic starts and mount hw-partitioned memory."""
        srv = getattr(self.io, "server", None)
        if srv is None or not (hasattr(srv, "url") and hasattr(srv, "call")):
            return self.hardware_profile
        use_mixed = self.probe_mixed if probe_mixed is None else probe_mixed
        hw_profile = probe_hardware_profile(
            srv,
            info=info,
            candidate_chunks=candidate_chunks or ACTIONS.get("chunked_prefill_size"),
            probe_mixed=use_mixed,
            initial_config=self.current,
        )
        self.hardware_profile = hw_profile
        if hasattr(self.agent, "set_hardware_profile"):
            self.agent.set_hardware_profile(hw_profile)
        (self.root / "hardware_profile.json").write_text(
            json.dumps(hw_profile, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # Clear any lifecycle rows emitted by warmup/probe requests so trace RID integrity stays exact.
        lifecycle_target = getattr(srv, "lifecycle_target", None)
        if lifecycle_target is not None:
            try:
                lifecycle_target.write_text("")
            except Exception:
                pass
        else:
            lc = self.root / "lifecycle.tsv"
            if lc.exists() and not lc.is_symlink():
                try:
                    lc.write_text("")
                except Exception:
                    pass
        if self.memory_store is None and self.memory_dir is not None:
            fp = compute_hw_fingerprint(hw_profile)
            self.memory_store = MemoryStore(self.memory_dir, fp)
            if hasattr(self.agent, "set_memory_store"):
                self.agent.set_memory_store(self.memory_store)
            if self.dream_agent is None and self.dream_every > 0:
                self.dream_agent = DreamAgent(mode=self.agent.mode, model=getattr(self.agent, "model", None))
        self.log(
            "hardware_probed",
            isolated_tpot_ms=hw_profile.get("isolated_tpot_ms"),
            prefill_ms_by_tokens=hw_profile.get("prefill_ms_by_tokens"),
            hw_fingerprint=compute_hw_fingerprint(hw_profile),
        )
        return hw_profile

    def wait_for_dreams(self, timeout=180):
        """Wait for any in-flight background Dream consolidation threads before exit."""
        for th in list(self._dream_threads):
            if th.is_alive():
                th.join(timeout=timeout)
        self._dream_threads = [th for th in self._dream_threads if th.is_alive()]

    def log(self, event, **fields):
        t = self.io.now()
        if getattr(getattr(self.io, "obs", None), "t0", None) == 0:
            t = 0.0
        append(self.root / "events.jsonl", dict(t=t, event=event, **fields))

    def switch(self, c, why):
        sent = self.io.now()
        try:
            response = self.io.server.switch(c)
        except Exception as exc:
            raise EngineError(f"hot switch: {exc}", config=c) from exc
        self.current = c
        self.last_switch = self.io.now()
        self.log(
            "switch",
            reason=why,
            config=c,
            sent=sent,
            ack=self.last_switch,
            response=response,
        )

    def view(self, parts, label, asof=None):
        v = self.io.view(parts, asof)
        if v:
            v["parts"] = parts
            append(
                self.root / "windows.jsonl",
                dict(
                    t=self.io.now(),
                    label=label,
                    asof=asof,
                    parts=parts,
                    phi=v["phi"],
                    **v["e"],
                    pending=v["pending"],
                    frozen=v["frozen"],
                    controller_config=self.current,
                ),
            )
        return v if v and v["e"]["arrivals"] >= self.min_requests else None

    def anchor_shift(self, phi, window_start, ref=None):
        ref = self.anchor if ref is None else ref
        if ref is None:
            return None
        vector = shift(ref, phi, self.theta)
        return (*vector[:4], 0, 0) if window_start < self.warmup_seconds else vector

    def block(self, c, base, label):
        self.switch(c, label)
        start = self.last_switch
        prev = set()
        step_s = 15
        n_steps = max(2, self.trial_seconds // step_s)
        for i in range(1, n_steps + 1):
            self.io.wait(start + step_s * i)
            if self.watchdog and base and label.startswith("New"):
                v = self.view(((start + step_s * (i - 1), start + step_s * i),), "watch")
                if v:
                    danger = disaster(base, v, self.slo)
                    if danger & prev:
                        raise Watchdog(v, danger & prev)
                    prev = danger
                else:
                    prev = set()
        return ((start + self.settle_seconds, start + step_s * n_steps),)

    def _active_cooldown_sigs(self, now=None):
        t = self.io.now() if now is None else now
        expired = [sig for sig, exp_t in self.action_cooldowns.items() if t >= exp_t]
        for sig in expired:
            self.action_cooldowns.pop(sig, None)
            self.action_failures.pop(sig, None)
        return set(self.action_cooldowns.keys())

    def _record_action_failure(self, old, c, *, force_cooldown=False, duration=None):
        if not self.verify_rollback or self.action_cooldown_seconds <= 0:
            return
        sig = _action_signature(old, c)
        if not sig:
            return
        cnt = self.action_failures.get(sig, 0) + 1
        self.action_failures[sig] = cnt
        if force_cooldown or cnt >= self.action_fail_limit:
            dur = int(duration) if duration is not None else self.action_cooldown_seconds
            exp_t = self.io.now() + dur
            self.action_cooldowns[sig] = max(self.action_cooldowns.get(sig, 0.0), exp_t)
            self.log(
                "action_cooldown",
                action=dict(sig),
                failures=cnt,
                until=round(self.action_cooldowns[sig], 1),
                forced=bool(force_cooldown),
            )

    def _clear_action_cooldowns(self, reason):
        if self.action_cooldowns or self.action_failures:
            self.log("action_cooldowns_cleared", reason=reason, count=len(self.action_cooldowns))
        self.action_cooldowns.clear()
        self.action_failures.clear()

    def _arm_post_commit_watch(self, prev_safe, committed_cfg, base_view, new_view):
        if not self.post_commit_watchdog or prev_safe == committed_cfg:
            self.post_commit_watch = None
            return
        ref = new_view or base_view
        if not ref:
            self.post_commit_watch = None
            return
        b_wait = float((base_view or ref)["e"].get("waiting") or 0.0)
        n_wait = float(ref["e"].get("waiting") or 0.0)
        b_j2 = float((base_view or ref)["score"].j) if isfinite((base_view or ref)["score"].j) else 1.0
        n_j2 = float(ref["score"].j) if isfinite(ref["score"].j) else b_j2
        b_js = (base_view or ref)["score"].joint_slo
        n_js = ref["score"].joint_slo
        ref_js = max(x for x in (b_js, n_js) if x is not None) if (b_js is not None or n_js is not None) else None
        self.post_commit_watch = dict(
            prev_safe=dict(prev_safe),
            committed_cfg=dict(committed_cfg),
            committed_at=self.io.now(),
            baseline_waiting=min(b_wait, n_wait) if n_wait > 0 else b_wait,
            baseline_j2=max(0.5, min(b_j2, n_j2)),
            baseline_joint_slo=ref_js,
            baseline_phi=ref["phi"],
            changed=diff_config(prev_safe, committed_cfg),
            consec_bad=0,
        )

    def propose(self, base, reflection):
        errors = []
        allow_cap_cut = bool(
            getattr(self.agent, "allow_unconstrained_capacity_cut", False)
        )
        active_cd = set() if allow_cap_cut else self._active_cooldown_sigs()
        for _ in range(3):
            context = dict(
                W_6d=base["phi"],
                E=base["e"],
                slo_ms=self.slo,
                guard_limits=dict(ALPHA),
                trigger=self.reason,
                current=self.current,
                actions=ACTIONS,
                startup=self.io.server.limits,
                metric_names=sorted(METRICS),
                directions=sorted(DIRECTIONS),
                reflection=reflection,
                history=(
                    []
                    if (not self.k or self.memory_store is not None)
                    else self.history.nearest(base["phi"], self.slo, self.k)
                ),
                rejection_feedback=list(errors),
            )
            if active_cd:
                context["action_cooldowns"] = [dict(sig) for sig in sorted(active_cd, key=str)]
            base_parts = base.get("parts")
            v = self.anchor_shift(
                base["phi"], base_parts[0][0] if base_parts else self.io.now()
            )
            if v is not None:
                context["anchor_shift"] = dict(
                    vector=v,
                    norm=hypot(*v),
                    dominant=max(range(6), key=lambda i: abs(v[i])),
                )
            enrich = getattr(self.agent, "enrich_context", None)
            if callable(enrich):
                context = enrich(context)
            proposal = None
            try:
                proposal = self.agent.propose_online(
                    context, lambda: self.io.wait(self.io.now())
                )
                self.io.wait(self.io.now())
                already_tried = [
                    r["tried_cfg"] for r in (reflection or []) if r.get("tried_cfg")
                ]
                c = validate(
                    proposal,
                    self.io.server.limits,
                    self.history.blocked,
                    self.current,
                    tried=already_tried,
                    retract=1 if allow_cap_cut else (base["e"].get("retract") or 0),
                    token_breached=(
                        True if allow_cap_cut else ("token" in _safe_flags(base["score"]))
                    ),
                    cooled_down_sigs=active_cd,
                )
                append(
                    self.root / "agent.jsonl",
                    dict(t=self.io.now(), input=context, output=proposal),
                )
                return proposal, c
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors.append(str(exc))
                append(
                    self.root / "agent.jsonl",
                    dict(
                        t=self.io.now(), input=context, output=proposal, error=str(exc)
                    ),
                )
                # Transport retries belong to the client. Only a malformed
                # proposal benefits from another round with rejection feedback.
                if isinstance(exc, OSError):
                    return None, None
        return None, None

    def evaluate(self, old_parts, new_parts, old, c):
        n = self.view(new_parts, "trial")
        o = self.view(old_parts, "baseline")
        if not o or not n:
            self.log("insufficient_evidence", reason="empty or undersized trial window")
            return "inconclusive", o, n
        drift_norm = hypot(*shift(o["phi"], n["phi"]))
        if self.severe_drift_norm is not None and drift_norm >= self.severe_drift_norm:
            o_flags = _safe_flags(o["score"])
            n_flags = _safe_flags(n["score"])
            o_itl = o["e"].get("itl_p99") or 0.0
            n_itl = n["e"].get("itl_p99")
            # Low-RPS / bursty small-sample noise can produce large W_6d drift_norm even when
            # a chunk cut decisively repairs severe ITL violations (e.g. 766ms -> 130ms on 4B).
            # Let verified heavy-ITL chunk repairs proceed to normal DEB scoring instead of
            # unconditionally rejecting them as risky_cut.
            is_heavy_itl_repair = (
                "token" in o_flags
                and c["chunked_prefill_size"] < old["chunked_prefill_size"]
                and c["schedule_policy"] == old["schedule_policy"]
                and c["max_running_requests"] >= old["max_running_requests"]
                and bool(c.get("enable_mixed_chunk")) == bool(old.get("enable_mixed_chunk"))
                and o_itl > 1.5 * self.slo
                and n_itl is not None
                and n_itl <= 0.75 * o_itl
                and not diverging(n)
                and not j2_regressed(
                    o["score"],
                    n["score"],
                    j_tol=self.drift_j_max_ratio,
                    j_abs_tol=self.drift_j_abs_tol,
                )
                and not joint_slo_regressed(o["score"], n["score"], max_drop=self.joint_max_drop)
            )
            if is_heavy_itl_repair:
                self.log(
                    "drift_itl_override",
                    reason=(
                        f"heavy ITL repair under small-sample drift (norm={drift_norm:.2f}, "
                        f"itl_p99 {o_itl:.1f}->{n_itl:.1f}ms); forwarding to DEB"
                    ),
                )
            else:
                risky_cut = _is_risky_capacity_cut(old, c)
                risky_policy = _is_starvation_prone_switch(old, c)
                risky_chunk_up = (
                    "token" in o_flags
                    and c["chunked_prefill_size"] > old["chunked_prefill_size"]
                )
                queue_div = diverging(n) and n["e"]["waiting_last"] >= max(
                    8.0, 2.0 * (o["e"].get("waiting") or 0.0) + 4.0
                )
                joint_drop = joint_slo_regressed(
                    o["score"], n["score"], max_drop=self.joint_max_drop
                )
                unmitigated_breach = False
                if n_flags:
                    if not o_flags or not (n_flags <= o_flags):
                        unmitigated_breach = True
                    elif all(tot for _, tot in o["score"].counts.values()) and all(
                        tot for _, tot in n["score"].counts.values()
                    ):
                        if not has_severity_gain(
                            o["score"],
                            n["score"],
                            o_flags,
                            joint_max_drop=self.joint_max_drop,
                            old_retract=o["e"].get("retract"),
                            new_retract=n["e"].get("retract"),
                            old_tpot=o["e"].get("tpot_ms"),
                            new_tpot=n["e"].get("tpot_ms"),
                            old_itl_p99=o["e"].get("itl_p99"),
                            new_itl_p99=n["e"].get("itl_p99"),
                            slo_ms=self.slo,
                        ):
                            unmitigated_breach = True
                    else:
                        unmitigated_breach = True
                j_old = o["score"].j
                j_new = n["score"].j
                severe_j_degradation = (
                    isfinite(j_old)
                    and isfinite(j_new)
                    and j_new > max(self.drift_j_max_ratio * j_old, j_old + self.drift_j_abs_tol)
                )
                if (
                    risky_cut
                    or risky_policy
                    or risky_chunk_up
                    or unmitigated_breach
                    or severe_j_degradation
                    or queue_div
                    or joint_drop
                ):
                    reasons = []
                    if risky_cut:
                        reasons.append("risky capacity reduction")
                    if risky_policy:
                        reasons.append(f"starvation-prone policy switch ({c['schedule_policy']})")
                    if risky_chunk_up:
                        reasons.append("chunk increase under token breach")
                    if unmitigated_breach:
                        reasons.append(f"unmitigated guard breach ({','.join(sorted(n_flags))})")
                    if severe_j_degradation:
                        reasons.append(f"severe J2 degradation ({j_old:.3f}->{j_new:.3f})")
                    if queue_div:
                        reasons.append("diverging queue")
                    if joint_drop:
                        reasons.append("joint SLO regression")
                    self.log(
                        "inconclusive_drift",
                        reason=(
                            f"regime drift during trial (norm={drift_norm:.2f} >= {self.severe_drift_norm}); "
                            f"rollback due to {' + '.join(reasons)}"
                        ),
                    )
                    return "inconclusive", o, n
                self.log(
                    "trial_drift",
                    reason=f"regime drift during trial (norm={drift_norm:.2f} >= {self.severe_drift_norm})",
                )
                return "accepted_drift", o, n
        if self.switchback:
            if not comparable(o, n):
                self._last_trial_meta["switchback_used"] = True
                self.log("switchback")
                old_parts = self.block(old, None, "Old-switchback")
                o = self.view(old_parts, "fresh_old")
                if not o:
                    self.log(
                        "insufficient_evidence", reason="empty or undersized Old switchback"
                    )
                    return "inconclusive", o, n
                if not comparable(o, n):
                    self.log("inconclusive_drift", reason="switchback comparison (ABA removed)")
                    return "inconclusive", o, n
        changed = {k for k in c if c[k] != old[k]}
        if changed == {"radix_eviction_policy"} and not n["e"]["eviction_count"]:
            self.log("insufficient_evidence", reason="no observed eviction")
            return "inconclusive", o, n
        if not all(total for v in (o, n) for _, total in v["score"].counts.values()):
            self.log("insufficient_evidence", reason="empty exposure in trial window")
            return "inconclusive", o, n
        graces = (0, 10) if self.trial_seconds <= 45 else (0, 15, 30)
        horizon = graces[-1]
        old_close, new_close = old_parts[-1][1], new_parts[-1][1]
        self.io.wait(old_close + horizon)
        o = self.view(old_parts, "old_tail", old_close + horizon)
        for grace in graces:
            self.io.wait(new_close + grace)
            n = self.view(new_parts, "new_tail", new_close + grace)
            if not n or not n["score"].pending:
                break
        if not o or not n:
            return "inconclusive", o, n
        allow_nd = (
            not (self.reason or "").startswith("guard:")
            and not (
                _is_starvation_prone_switch(old, c)
                and (o["e"].get("waiting") or 0.0) >= 1.0
            )
        )
        verdict = decide(
            o["score"],
            n["score"],
            non_degradation=self.non_degradation,
            allow_non_degradation=allow_nd,
            j_tol=self.j_degradation_tol,
            j_abs_tol=self.j_abs_tol,
            joint_max_drop=self.joint_max_drop,
            old_retract=o["e"].get("retract"),
            new_retract=n["e"].get("retract"),
            old_tpot=o["e"].get("tpot_ms"),
            new_tpot=n["e"].get("tpot_ms"),
            old_itl_p99=o["e"].get("itl_p99"),
            new_itl_p99=n["e"].get("itl_p99"),
            slo_ms=self.slo,
        )
        if (
            verdict in ACCEPT
            and diverging(n)
            and n["e"]["waiting_last"] >= max(8.0, 2.0 * (o["e"].get("waiting") or 0.0) + 4.0)
        ):
            self.log(
                "queue_diverging_reject",
                verdict_before=verdict,
                waiting_first=round(n["e"]["waiting_first"], 2),
                waiting_last=round(n["e"]["waiting_last"], 2),
            )
            verdict = "queue_diverging"
        return verdict, o, n

    def fault(self, tried, old, reason):
        self.history.block(tried, reason)
        self.log("tier0", error=reason, blacklisted=tried)
        if old in self.history.blocked:
            old = next(
                (
                    c
                    for c in reversed(self.safe_configs)
                    if c not in self.history.blocked
                ),
                None,
            )
            if old is None:
                raise RuntimeError(
                    "No previously verified safe configuration survives the blacklist"
                )
        self.io.fault.clear()
        if self.io.server.alive():
            try:
                self.switch(old, "tier0_rollback")
                return
            except EngineError:
                pass
        self.io.server.restart(old)
        self.current = old
        self.last_switch = self.io.now()
        self.log("restart", config=old)

    def trial(self, c, old, base, parts):
        self._last_trial_meta = {
            "switchback_used": False,
            "watchdog_signals": None,
            "recovered_after_rollback": None,
        }
        try:
            new_parts = self.block(c, base, "New1")
            return self.evaluate(parts, new_parts, old, c)
        except Watchdog as exc:
            self.switch(old, "tier1_rollback")
            t = self.last_switch
            self.io.wait(t + self.recovery_seconds)
            recovery = self.view(((t, t + self.recovery_seconds),), "recovery")
            stable = bool(
                recovery
                and comparable(base, recovery, TRIGGER)
                and comparable(exc.view, recovery, TRIGGER)
                and not disaster(base, recovery, self.slo, window_seconds=self.recovery_seconds)
                and (_safe_flags(base["score"]) or settled(base, recovery))
            )
            self._last_trial_meta["watchdog_signals"] = sorted(exc.signals)
            self._last_trial_meta["recovered_after_rollback"] = stable
            decision = "watchdog_reject" if stable else "inconclusive"
            self.log(
                "tier1",
                reason=str(exc),
                attribution=decision,
                base_breaches=sorted(_safe_flags(base["score"])),
                rollback_ack=t,
            )
            return decision, base, exc.view

    def exit(self, status, v):
        assessed_exit = status in ("commit", "budget_exhausted")
        if assessed_exit and self.current not in self.safe_configs:
            self.safe_configs.append(self.current)
        if assessed_exit or status == "accepted_drift":
            self.anchor = v["phi"]
            self.hold_until = 0
            self.hold_baseline = None
            if assessed_exit and all(n for _, n in v["score"].counts.values()) and v["score"].flags():
                self.hold_until = self.io.now() + self.hold_duration
                self.hold_baseline = v
        self.cool_until = self.io.now() + (
            self.entry if status != "inconclusive" else min(60, self.trial_seconds)
        )
        self.prev_shift = None
        self.prev_flags = set()
        self.log(
            status, anchor=self.anchor, config=self.current, hold_until=self.hold_until
        )

    def _record_memory_episode(self, why, initial_before, attempt_records, final_status):
        if self.memory_store is None or self.memory_readonly or not attempt_records:
            return
        ep = self.memory_store.append_episode(
            {
                "trigger": why,
                "slo_ms": self.slo,
                "initial_before": initial_before,
                "attempts": attempt_records,
                "final_status": final_status,
                "final_config": dict(self.current),
            }
        )
        self.log("memory_recorded", episode_id=ep["episode_id"], attempts=len(attempt_records), final_status=final_status)
        if self.dream_agent is not None and self.dream_every > 0:
            do_dream, d_reason = should_trigger_dream(self.memory_store, every_n=self.dream_every)
            if do_dream:
                self.log("dream_triggered", reason=d_reason, episode_id=ep["episode_id"])
                th = self.dream_agent.run_dream_async(
                    self.memory_store,
                    hardware_profile=self.hardware_profile,
                    trigger_reason=d_reason,
                )
                self._dream_threads.append(th)

    def _try_refresh_old_baseline(self, parts):
        """Refresh Old baseline right before switching using clean telemetry gathered during LLM wait."""
        t_now = self.io.now()
        if not parts or (t_now - parts[-1][1]) < 1.0:
            return parts, None, False
        before_span = self.trial_seconds - self.settle_seconds
        min_clean_start = (
            self.last_switch + self.settle_seconds if self.last_switch > 0 else 0.0
        )
        fresh_start = max(min_clean_start, t_now - before_span)
        if (t_now - fresh_start) < 0.8 * before_span:
            return parts, None, False
        fresh_parts = ((fresh_start, t_now),)
        fresh_base = self.view(fresh_parts, "before_pre_switch")
        if not fresh_base:
            return parts, None, False
        return fresh_parts, fresh_base, True

    def episode(self, parts, why):
        self.reason = why
        if why == "arrival_drift":
            self._clear_action_cooldowns("arrival_drift")
        self.last_safe = self.current
        old = self.current.copy()
        episode_initial_old = old.copy()
        base = self.view(parts, "before")
        if not base:
            return
        episode_initial_base = base
        initial_before = summarize_view_facts(base, self.io.obs, config=old)
        attempt_records = []
        self.log("episode", reason=why, baseline=old)
        feedback = []
        banked = None
        status = "inconclusive"
        triggered_guards = (
            set(why.split(":", 1)[1].split(",")) if why.startswith("guard:") else set()
        )
        for attempt in range(1, self.max_attempts + 1):
            if self.io.now() + self.trial_seconds > self.io.seconds:
                break
            decision_base = base
            propose_t0 = self.io.now()
            proposal, c = self.propose(base, feedback)
            propose_latency_s = round(max(0.0, self.io.now() - propose_t0), 2)
            if c is None or self.io.now() + self.trial_seconds > self.io.seconds:
                if c is None and attempt == 1 and self._active_cooldown_sigs() and why.startswith("guard:"):
                    status = "budget_exhausted"
                break

            old_refreshed = False
            pre_switch_drift = None
            reproposed_on_stale = False
            if self.pre_switch_refresh:
                fresh_parts, fresh_base, did_refresh = self._try_refresh_old_baseline(parts)
            else:
                fresh_parts, fresh_base, did_refresh = parts, base, False
            if did_refresh:
                old_refreshed = True
                pre_switch_drift = hypot(*shift(decision_base["phi"], fresh_base["phi"]))
                self.log(
                    "pre_switch_refresh",
                    attempt=attempt,
                    old_parts=parts,
                    fresh_parts=fresh_parts,
                    propose_latency_s=propose_latency_s,
                    pre_switch_drift_norm=round(pre_switch_drift, 3),
                    old_j2=round(decision_base["score"].j, 3),
                    fresh_j2=round(fresh_base["score"].j, 3),
                )
                # Scheme A Check 1: if a guard trigger self-healed while waiting for LLM, skip switching.
                if triggered_guards:
                    fresh_flags = _safe_flags(fresh_base["score"])
                    if (
                        not (fresh_flags & triggered_guards)
                        and not fresh_flags
                        and fresh_base["score"].j <= max(0.4, 0.7 * decision_base["score"].j)
                    ):
                        self.log(
                            "pre_switch_self_healed",
                            attempt=attempt,
                            reason=why,
                            fresh_j2=round(fresh_base["score"].j, 3),
                            propose_latency_s=propose_latency_s,
                        )
                        parts, base = fresh_parts, fresh_base
                        status = "self_healed"
                        break
                # Scheme A Check 2: if heavy regime drift happened during LLM thinking, drop stale proposal & re-ask once.
                if (
                    self.pre_switch_stale_norm is not None
                    and pre_switch_drift >= self.pre_switch_stale_norm
                ):
                    self.log(
                        "stale_proposal",
                        attempt=attempt,
                        pre_switch_drift_norm=round(pre_switch_drift, 3),
                        dropped_config=c,
                        propose_latency_s=propose_latency_s,
                    )
                    parts, base = fresh_parts, fresh_base
                    if self.io.now() + self.trial_seconds > self.io.seconds:
                        break
                    reproposed_on_stale = True
                    decision_base = base
                    re_t0 = self.io.now()
                    proposal, c = self.propose(base, feedback)
                    propose_latency_s = round(
                        propose_latency_s + max(0.0, self.io.now() - re_t0), 2
                    )
                    if c is None or self.io.now() + self.trial_seconds > self.io.seconds:
                        break
                    # Final back-to-back Old alignment after single re-propose (no further re-ask).
                    fp2, fb2, did_refresh2 = self._try_refresh_old_baseline(parts)
                    if did_refresh2:
                        pre_switch_drift = hypot(*shift(decision_base["phi"], fb2["phi"]))
                        self.log(
                            "pre_switch_refresh",
                            attempt=attempt,
                            old_parts=parts,
                            fresh_parts=fp2,
                            propose_latency_s=propose_latency_s,
                            pre_switch_drift_norm=round(pre_switch_drift, 3),
                            old_j2=round(decision_base["score"].j, 3),
                            fresh_j2=round(fb2["score"].j, 3),
                            after_repropose=True,
                        )
                        parts, base = fp2, fb2
                else:
                    parts, base = fresh_parts, fresh_base

            o = base
            n = None
            fault_error = None
            try:
                if not self.verify_rollback:
                    self._last_trial_meta = {}
                    try:
                        n_parts = self.block(c, base, "DirectApply")
                        n = self.view(n_parts, "direct_apply") or base
                        decision = "direct_apply"
                    except Horizon:
                        n = base
                        decision = "direct_apply"
                    accepted = True
                else:
                    try:
                        decision, o, n = self.trial(c, old, base, parts)
                    except Horizon:
                        decision = "inconclusive"
                    accepted = decision in ACCEPT or decision == "accepted_drift"
                    if accepted:
                        if self.current != c:
                            self.switch(c, "commit_after_switchback")
                    elif self.current != old:
                        self.switch(old, "rollback")
            except EngineError as exc:
                fault_error = str(exc)
                self.fault(exc.config or self.current, old, fault_error)
                decision = "tier0"
                accepted = False
            delta, matches, verified = effects(
                (o or base)["e"], n["e"] if n else {}, proposal["predicted_effects"]
            )
            if decision == "accepted_drift":
                matches = dict.fromkeys(matches)
                verified = None
            row = dict(
                timestamp=time.time(),
                slo_profile=self.slo,
                W_6d=(n or base)["phi"],
                L_out_diag={
                    k: (n or base)["e"][k]
                    for k in ("mean_output", "cv_output", "completed_cohort")
                },
                old_cfg=old,
                tried_cfg=c,
                predicted_effects=proposal["predicted_effects"],
                observed_effects=delta,
                verdict=decision,
                trigger_reason=why,
                accepted=accepted,
                **after_snapshot(n),
                bottleneck_diagnosis=proposal["bottleneck_diagnosis"],
                effect_matches=matches,
                prediction_all_matched=verified,
            )
            self.history.record(row)
            fb_row = dict(row, rolled_back=not accepted)
            if decision == "keep":
                fb_row["outcome_note"] = (
                    "CANDIDATE REJECTED & ROLLED BACK (verdict='keep' means keep OLD baseline; do NOT re-propose this tried_cfg)"
                )
            elif decision == "degraded":
                fb_row["outcome_note"] = (
                    "CANDIDATE REJECTED & ROLLED BACK (J2 degraded beyond non-degradation tolerance; do NOT re-propose this tried_cfg)"
                )
            feedback.append(fb_row)
            observe = getattr(self.agent, "observe_outcome", None)
            if callable(observe):
                observe(
                    candidate_cfg=c,
                    old_cfg=old,
                    before_view=o or base,
                    after_view=n,
                    verdict=decision,
                    accepted=accepted,
                    trigger=why,
                )
            meta = dict(self._last_trial_meta)
            att_record = {
                "attempt": attempt,
                "before": summarize_view_facts(o or base, self.io.obs, config=old),
                "action": {
                    "changed": diff_config(old, c),
                    "diagnosis": proposal.get("bottleneck_diagnosis", ""),
                    "rationale": proposal.get("rationale", ""),
                    "predicted_effects": proposal.get("predicted_effects"),
                },
                "after": summarize_view_facts(n, self.io.obs, config=c) if n else None,
                "outcome": {
                    "verdict": decision,
                    "accepted": accepted,
                    "rolled_back": not accepted,
                    "switchback_used": bool(meta.get("switchback_used")),
                    "watchdog_signals": meta.get("watchdog_signals"),
                    "recovered_after_rollback": meta.get("recovered_after_rollback"),
                    "error": fault_error,
                    "prediction_all_matched": verified,
                },
                "timing": {
                    "propose_latency_s": propose_latency_s,
                    "old_refreshed": old_refreshed,
                    "pre_switch_drift_norm": (
                        round(pre_switch_drift, 3) if pre_switch_drift is not None else None
                    ),
                    "reproposed_on_stale": reproposed_on_stale,
                },
            }
            if old_refreshed and (attempt > 1 or reproposed_on_stale):
                att_record["decision_before"] = summarize_view_facts(
                    decision_base, self.io.obs, config=old
                )
            attempt_records.append(att_record)
            self.log("trial_result", attempt=attempt, decision=decision)
            if not accepted and decision != "tier0":
                self._record_action_failure(
                    old,
                    c,
                    force_cooldown=(decision in ("watchdog_reject", "queue_diverging")),
                )
            if decision in ("repair", "gain", "non_degraded"):
                self._arm_post_commit_watch(old, c, o or base, n)
                self._record_memory_episode(why, initial_before, attempt_records, "commit")
                return self.exit("commit", n)
            if decision in ("accepted_drift", "direct_apply"):
                if decision == "accepted_drift":
                    self._arm_post_commit_watch(old, c, o or base, n)
                self._record_memory_episode(why, initial_before, attempt_records, decision)
                self.last_safe = c
                self.cool_until = 0
                self.hold_until = 0
                self.hold_baseline = None
                self.prev_flags = set(row["after_breaches"])
                if self.anchor is None:
                    self.anchor = n["phi"]
                n_parts = n.get("parts") or ()
                n_start = n_parts[0][0] if n_parts else self.io.now()
                n_end = n_parts[-1][1] if n_parts else self.io.now()
                vector = self.anchor_shift(n["phi"], n_start)
                self.prev_shift = vector
                self.log(
                    decision,
                    config=c,
                    anchor=self.anchor,
                    W_after=n["phi"],
                    prev_shift=vector,
                    prev_flags=sorted(self.prev_flags),
                )
                return n_end
            if decision == "severity_gain":
                # Use the actual scored candidate cohort, including both wings after ABA.
                old, base, parts = c, n, n["parts"]
                banked = n
                self.last_safe = c
                if c not in self.safe_configs:
                    self.safe_configs.append(c)
                self.log(
                    "banked_improvement",
                    attempt=attempt,
                    config=c,
                    parts=parts,
                    after_breaches=row["after_breaches"],
                )
                continue
            if decision in ("inconclusive", "tier0"):
                status = decision
                break
            if attempt == self.max_attempts:
                base = o or base
                status = "budget_exhausted"
                break
            if decision == "watchdog_reject":
                continue
            t = self.io.now()
            try:
                self.io.wait(t + self.recovery_seconds)
                v = self.view(((t, t + self.recovery_seconds),), "retry_recovery")
                if not comparable(base, v, TRIGGER):
                    status = "inconclusive"
                    break
                if not _safe_flags(base["score"]) and not settled(base, v):
                    self.log(
                        "refresh_needed",
                        base_breaches=sorted(_safe_flags(base["score"])),
                        base_parts=parts,
                        recovery_parts=v.get("parts"),
                    )
                    parts = self.block(old, None, "Old-refresh")
                    fresh = self.view(parts, "retry_baseline")
                    if not fresh or not all(
                        tot for _, tot in fresh["score"].counts.values()
                    ):
                        break
                    base = fresh
            except Horizon:
                break
        if banked is not None and self.current == old:
            self._arm_post_commit_watch(episode_initial_old, old, episode_initial_base, banked)
            self._record_memory_episode(why, initial_before, attempt_records, "commit")
            return self.exit("commit", banked)
        self._record_memory_episode(why, initial_before, attempt_records, status)
        self.exit(status, base)

    def run(self):
        start = 0.0
        while start < self.io.seconds:
            try:
                return self.steady(start)
            except EngineError as exc:
                self.fault(exc.config or self.current, self.last_safe, str(exc))
                self.prev_flags = set()
                self.prev_shift = None
                start = self.io.now()

    def _check_post_commit_watchdog(self, end):
        """Continuous post-commit protection: roll back runaway committed configs without waiting for LLM."""
        watch = self.post_commit_watch
        if not self.post_commit_watchdog or not watch:
            return False
        if self.current != watch["committed_cfg"]:
            self.post_commit_watch = None
            return False
        step = self.post_commit_step
        v = self.view(((max(watch["committed_at"], end - step), end),), "post_commit_watch", end)
        if not v:
            watch["consec_bad"] = 0
            return False
        sigs = post_commit_disaster(watch, v, self.slo, window_seconds=step)
        if sigs:
            watch["consec_bad"] = watch.get("consec_bad", 0) + 1
            if watch["consec_bad"] >= 2:
                prev_safe = watch["prev_safe"]
                bad_cfg = watch["committed_cfg"]
                self.switch(prev_safe, "post_commit_rollback")
                self.last_safe = prev_safe
                self.post_commit_watch = None
                self.prev_flags = set()
                self.prev_shift = None
                self.hold_until = 0
                self.hold_baseline = None
                self.cool_until = end + min(60, self.trial_seconds)
                self._record_action_failure(
                    prev_safe,
                    bad_cfg,
                    force_cooldown=True,
                    duration=max(600, 2 * self.action_cooldown_seconds),
                )
                self.log(
                    "post_commit_watchdog",
                    signals=sorted(sigs),
                    rolled_back_from=bad_cfg,
                    restored_to=prev_safe,
                    waiting=round(v["e"]["waiting"], 2),
                    j2=round(v["e"]["j2"], 3),
                    joint_slo_pct=v["e"].get("joint_slo_pct"),
                    ttft_p95=round(v["e"]["ttft_p95"], 3) if v["e"].get("ttft_p95") is not None else None,
                    elapsed_since_commit_s=round(end - watch["committed_at"], 1),
                )
                self._record_memory_episode(
                    "post_commit_watchdog",
                    summarize_view_facts(v, self.io.obs, config=bad_cfg),
                    [
                        {
                            "attempt": 1,
                            "before": None,
                            "action": {
                                "changed": watch["changed"],
                                "rationale": "post-commit watchdog detected delayed degradation and restored prev_safe",
                                "predicted_effects": {},
                            },
                            "after": summarize_view_facts(v, self.io.obs, config=bad_cfg),
                            "outcome": {
                                "verdict": "post_commit_rollback",
                                "accepted": False,
                                "rolled_back": True,
                                "watchdog_signals": sorted(sigs),
                            },
                        }
                    ],
                    "post_commit_rollback",
                )
                return True
        else:
            watch["consec_bad"] = 0
        return False

    def steady(self, start):
        next_guard = start + self.guard_window
        previous_hold_drift = None
        entry_start = start
        next_entry = start + self.entry
        next_pcw = (
            start + self.post_commit_step
            if (self.post_commit_watchdog and self.post_commit_watch)
            else float("inf")
        )
        before_span = self.trial_seconds - self.settle_seconds
        while min(next_guard, next_entry, next_pcw) <= self.io.seconds:
            end = min(next_guard, next_entry, next_pcw)
            self.io.wait(end)
            reason = None
            if end == next_pcw:
                rolled = self._check_post_commit_watchdog(end)
                if rolled:
                    previous_hold_drift = None
                    entry_start = self.io.now()
                    next_guard = entry_start + self.guard_window
                    next_entry = entry_start + self.entry
                    next_pcw = float("inf")
                    continue
                next_pcw = (
                    end + self.post_commit_step
                    if (self.post_commit_watchdog and self.post_commit_watch)
                    else float("inf")
                )
            if end == next_guard:
                v = self.view(((end - self.guard_window, end),), "guard", end)
                next_guard += self.guard_window
                new = (
                    {
                        m
                        for m, (k, n) in v["score"].counts.items()
                        if n and lower(k, n) > ALPHA[m]
                    }
                    if v
                    else set()
                )
                in_hold = end < self.hold_until and self.hold_baseline is not None
                hold_drift = (
                    self.anchor_shift(
                        v["phi"], end - self.guard_window, self.hold_baseline["phi"]
                    )
                    if in_hold and v
                    else None
                )
                if new & self.prev_flags:
                    if (
                        not in_hold
                        or persistent_shift(previous_hold_drift, hold_drift)
                        or v["e"]["j2"] > 1.5 * self.hold_baseline["e"]["j2"]
                    ):
                        reason = "guard:" + ",".join(sorted(new & self.prev_flags))
                previous_hold_drift = hold_drift
                self.prev_flags = new
            if end == next_entry:
                v = self.view(((entry_start, end),), "entry", end)
                window_start = entry_start
                if not v and end - entry_start < self.warmup_seconds:
                    next_entry = entry_start + self.warmup_seconds
                else:
                    entry_start = end
                    next_entry = end + self.entry
                if v:
                    if self.anchor is None:
                        self.anchor = v["phi"]
                    vector = self.anchor_shift(v["phi"], window_start)
                    iso = (self.hardware_profile or {}).get("isolated_tpot_ms")
                    if iso is not None and iso > 0:
                        itl_headroom = min(
                            0.85 * self.slo,
                            max(0.5 * self.slo, iso + 0.6 * max(0.0, self.slo - iso)),
                        )
                    else:
                        itl_headroom = 0.5 * self.slo
                    headroom = (
                        v["e"]["itl_p99"] is not None
                        and v["e"]["itl_p99"] < itl_headroom
                        and v["e"]["j2"] < 0.3
                        and v["e"]["waiting"] < 1
                    )
                    if (
                        persistent_shift(self.prev_shift, vector)
                        and not headroom
                        and not self.prev_flags
                        and end >= self.cool_until
                        and not reason
                    ):
                        reason = "arrival_drift"
                    self.prev_shift = vector
                elif entry_start == end:
                    self.prev_shift = None
            if reason and self.io.now() + self.trial_seconds < self.io.seconds:
                trial_end = self.episode(((max(0.0, end - before_span), end),), reason)
                previous_hold_drift = None
                entry_start = (
                    trial_end
                    if isinstance(trial_end, (int, float))
                    else self.io.now()
                )
                next_guard = entry_start + self.guard_window
                next_entry = entry_start + self.entry
                next_pcw = (
                    entry_start + self.post_commit_step
                    if (self.post_commit_watchdog and self.post_commit_watch)
                    else float("inf")
                )
        self.io.wait(self.io.seconds)
