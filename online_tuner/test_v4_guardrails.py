"""Unit tests for the 5 P0 control-plane & hardware-calibrated upgrades."""

import tempfile
import unittest
from pathlib import Path

from .agent import DEFAULT, enrich_context, validate
from .controller import Controller, post_commit_disaster
from .deb import Score, decide


def _score(token=(0, 1000), ttft=(0, 100), ret=(0, 100), j=1.0, joint_slo=0.80):
    return Score({"token": token, "ttft": ttft, "ret": ret}, j=j, joint_slo=joint_slo)


def _view(
    phi,
    *,
    j=1.0,
    joint_slo=0.80,
    token=(0, 1000),
    ttft=(0, 100),
    ret=(0, 100),
    itl_p99=60.0,
    ttft_p95=2.0,
    waiting=2.0,
    waiting_first=2.0,
    waiting_last=2.0,
    parts=((0.0, 30.0),),
):
    return {
        "phi": phi,
        "parts": parts,
        "score": _score(token=token, ttft=ttft, ret=ret, j=j, joint_slo=joint_slo),
        "e": {
            "j2": j,
            "joint_slo_pct": round(100.0 * joint_slo, 2),
            "itl_p99": itl_p99,
            "ttft_p50": 0.6,
            "ttft_p95": ttft_p95,
            "ttft_p99": ttft_p95 * 1.5,
            "ttft_max": ttft_p95 * 2.0,
            "tpot_ms": 15.0,
            "waiting": waiting,
            "waiting_peak": max(waiting, waiting_last),
            "waiting_first": waiting_first,
            "waiting_last": waiting_last,
            "running": 20.0,
            "kv_usage": 0.7,
            "kv_peak": 0.8,
            "cache_hit_rate": 0.5,
            "cache_capture_gap": 0.02,
            "eviction_count": 5,
            "retract": 0,
            "mean_output": 150.0,
            "cv_output": 0.5,
            "completed_cohort": 50,
            "arrivals": 50,
            "counts": {"token": token, "ttft": ttft, "ret": ret},
        },
    }


class _DummyServer:
    def __init__(self):
        self.limits = dict(
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            max_running_requests=256,
        )
        self.switches = []

    def switch(self, cfg):
        self.switches.append(dict(cfg))


class _DummyObs:
    slo_ms = 100


class _DummyIO:
    def __init__(self):
        self.server = _DummyServer()
        self.obs = _DummyObs()
        self.t = 0.0
        self.seconds = 1200.0

    def now(self):
        return self.t

    def wait(self, target):
        self.t = max(self.t, float(target))


class _DummyAgent:
    mode = "mock"

    def propose_online(self, ctx, check):
        raise AssertionError("LLM should not be called during post-commit watchdog rollback")


class TestV4Guardrails(unittest.TestCase):
    def test_joint_slo_regression_blocks_repair_and_severity_gain(self):
        old_s = _score(token=(30, 1000), j=2.0, joint_slo=0.75)
        new_bad = _score(token=(2, 1000), j=2.1, joint_slo=0.68)  # -7 pp drop
        self.assertEqual(decide(old_s, new_bad, joint_max_drop=0.04), "joint_slo_regression")

        new_good = _score(token=(2, 1000), j=2.1, joint_slo=0.76)  # +1 pp gain
        self.assertEqual(decide(old_s, new_good, joint_max_drop=0.04), "repair")

        # Severity gain also blocked when Joint SLO drops > 4 pp
        old_b = _score(token=(50, 1000), j=2.0, joint_slo=0.72)
        new_b_drop = _score(token=(25, 1000), j=2.1, joint_slo=0.65)
        self.assertEqual(decide(old_b, new_b_drop, joint_max_drop=0.04), "still_breached")

        # Non-degradation disabled when allow_non_degradation=False (e.g. guard:* or LPM under queue)
        h_old = _score(j=1.0, joint_slo=0.80)
        h_new = _score(j=1.05, joint_slo=0.80)
        self.assertEqual(decide(h_old, h_new, non_degradation=True, allow_non_degradation=False), "keep")

    def test_starvation_prone_lpm_blocked_under_severe_drift_while_hrrn_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            io = _DummyIO()
            init = dict(DEFAULT, schedule_policy="hrrn", chunked_prefill_size=4096, max_prefill_tokens=8192, max_running_requests=256)
            ctl = Controller(io, _DummyAgent(), init, Path(td), trial_seconds=30, guard_window=30)
            v_old = _view((1.0, 8.0, 0.5, 0.4, 0.5, 0.5), j=2.0, joint_slo=0.72, parts=((0.0, 30.0),))
            # Severe drift (delta log rps = +0.5 -> norm = 0.5 / 0.15 = 3.33 >= 2.0)
            v_new = _view((1.5, 8.0, 0.5, 0.4, 0.5, 0.5), j=1.9, joint_slo=0.73, parts=((35.0, 60.0),))
            ctl.view = lambda parts, label, asof=None: v_old if label == "baseline" else v_new

            lpm_cand = dict(init, schedule_policy="lpm")
            dec, _, _ = ctl.evaluate(((0.0, 30.0),), ((35.0, 60.0),), init, lpm_cand)
            self.assertEqual(dec, "inconclusive")

            # Meanwhile switching fcfs -> hrrn (aging-fair) under healthy drift is still allowed
            fcfs_old = dict(init, schedule_policy="fcfs")
            dec_hrrn, _, _ = ctl.evaluate(((0.0, 30.0),), ((35.0, 60.0),), fcfs_old, init)
            self.assertEqual(dec_hrrn, "accepted_drift")

    def test_heavy_itl_chunk_repair_overrides_small_sample_drift(self):
        with tempfile.TemporaryDirectory() as td:
            io = _DummyIO()
            init = dict(DEFAULT, schedule_policy="hrrn", chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256)
            ctl = Controller(io, _DummyAgent(), init, Path(td), trial_seconds=30, guard_window=30)
            # Simulate Qwen3-4B: heavy ITL breach (766ms -> 130ms) with high small-sample drift_norm=4.5
            v_old = _view(
                (0.1, 8.5, 0.6, 0.4, 0.5, 0.4),
                token=(80, 1000),
                j=3.5,
                joint_slo=0.25,
                itl_p99=766.0,
                parts=((0.0, 30.0),),
            )
            v_new = _view(
                (0.8, 8.5, 0.6, 0.4, 0.5, 0.4),  # drift_norm = 0.7 / 0.15 = 4.67 >= 2.0
                token=(5, 1000),
                j=3.2,
                joint_slo=0.45,
                itl_p99=130.0,
                parts=((35.0, 60.0),),
            )
            ctl.view = lambda parts, label, asof=None: v_old if label in ("baseline", "old_tail") else v_new
            cand = dict(init, chunked_prefill_size=1024, max_prefill_tokens=2048)
            dec, _, _ = ctl.evaluate(((0.0, 30.0),), ((35.0, 60.0),), init, cand)
            self.assertEqual(dec, "repair")

    def test_per_action_failure_backoff_and_cooldown_validation(self):
        with tempfile.TemporaryDirectory() as td:
            io = _DummyIO()
            init = dict(DEFAULT, schedule_policy="hrrn", chunked_prefill_size=4096, max_prefill_tokens=8192, max_running_requests=256)
            ctl = Controller(io, _DummyAgent(), init, Path(td), action_cooldown_seconds=300, action_fail_limit=2)
            cand = dict(init, chunked_prefill_size=2048, max_prefill_tokens=4096)

            ctl._record_action_failure(init, cand)
            self.assertEqual(len(ctl._active_cooldown_sigs()), 0)
            ctl._record_action_failure(init, cand)
            sigs = ctl._active_cooldown_sigs()
            self.assertEqual(len(sigs), 1)

            proposal = {
                "bottleneck_diagnosis": "itl jitter",
                "candidate_config": cand,
                "predicted_effects": {"itl_p99": "down"},
                "rationale": "try 2048",
            }
            with self.assertRaises(ValueError):
                validate(proposal, io.server.limits, [], init, cooled_down_sigs=sigs)

            # arrival_drift clears cooldowns
            ctl._clear_action_cooldowns("arrival_drift")
            self.assertEqual(len(ctl._active_cooldown_sigs()), 0)

    def test_post_commit_watchdog_fast_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            io = _DummyIO()
            safe = dict(DEFAULT, schedule_policy="hrrn", chunked_prefill_size=4096, max_prefill_tokens=8192, max_running_requests=256)
            lpm = dict(safe, schedule_policy="lpm")
            ctl = Controller(io, _DummyAgent(), safe, Path(td), trial_seconds=30, guard_window=30)
            ctl.current = dict(lpm)
            v_ok = _view((1.0, 8.0, 0.5, 0.4, 0.5, 0.5), j=1.2, joint_slo=0.80, waiting=2.0, waiting_first=2.0, waiting_last=2.0)
            ctl._arm_post_commit_watch(safe, lpm, v_ok, v_ok)

            # Delayed starvation hits 60s later: waiting jumps 12 -> 38, TTFT P95 = 24s, Joint SLO collapses to 0.45
            v_bad = _view(
                (1.05, 8.0, 0.5, 0.4, 0.5, 0.5),
                j=7.5,
                joint_slo=0.45,
                ttft_p95=24.0,
                waiting=30.0,
                waiting_first=14.0,
                waiting_last=44.0,
            )
            self.assertTrue(bool(post_commit_disaster(ctl.post_commit_watch, v_bad, 100, window_seconds=15)))
            ctl.view = lambda parts, label, asof=None: v_bad

            io.t = 75.0
            self.assertFalse(ctl._check_post_commit_watchdog(75.0))  # 1st consecutive bad window
            self.assertEqual(ctl.current, lpm)
            io.t = 90.0
            self.assertTrue(ctl._check_post_commit_watchdog(90.0))   # 2nd consecutive bad window -> immediate rollback!
            self.assertEqual(ctl.current, safe)
            self.assertEqual(io.server.switches[-1], safe)
            self.assertTrue(len(ctl._active_cooldown_sigs()) >= 1)

    def test_hardware_calibrated_chunk_target_and_floor(self):
        # 4B hardware probe: iso_tpot=9.17ms -> decode headroom 36.7ms -> prefill budget 63.3ms
        # 1024=65.1ms (>63.3ms) is NOT below step budget; target=512 (40.1ms <= 63.3ms).
        hw_4b = {
            "isolated_tpot_ms": 9.17,
            "prefill_ms_by_tokens": {"512": 40.13, "1024": 65.13, "2048": 128.58, "4096": 273.25, "8192": 757.37},
        }
        obs_4b = {
            "W_6d": [0.1, 8.5, 0.5, 0.4, 0.5, 0.4],
            "E": {"tpot_ms": 20.0, "itl_p99": 775.0, "running": 10.0},
            "slo_ms": 100,
            "current": dict(DEFAULT, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256),
            "startup": {"chunked_prefill_size": 8192, "max_prefill_tokens": 16384, "max_running_requests": 256},
        }
        ctx_4b = enrich_context(obs_4b, hardware_profile=hw_4b)
        self.assertEqual(ctx_4b["derived_ratios"]["hardware_target_chunk"], 512)
        self.assertFalse(ctx_4b["derived_ratios"]["current_chunk_below_slo"])
        obs_4b_1024 = dict(obs_4b, current=dict(DEFAULT, chunked_prefill_size=1024, max_prefill_tokens=2048, max_running_requests=256))
        self.assertFalse(enrich_context(obs_4b_1024, hardware_profile=hw_4b)["derived_ratios"]["current_chunk_below_slo"])
        obs_4b_512 = dict(obs_4b, current=dict(DEFAULT, chunked_prefill_size=512, max_prefill_tokens=2048, max_running_requests=256))
        self.assertTrue(enrich_context(obs_4b_512, hardware_profile=hw_4b)["derived_ratios"]["current_chunk_below_slo"])

        # 0.6B hardware probe: iso_tpot=1.83ms -> decode headroom 15ms -> prefill budget 85ms
        # 4096 (60.8ms <= 85ms): current_chunk_below_slo == True, target == 4096 (unchanged!).
        hw_06b = {
            "isolated_tpot_ms": 1.83,
            "prefill_ms_by_tokens": {"512": 20.1, "1024": 18.9, "2048": 31.1, "4096": 60.8, "8192": 162.6},
        }
        obs_06b = dict(obs_4b, current=dict(DEFAULT, chunked_prefill_size=4096, max_prefill_tokens=8192, max_running_requests=256))
        ctx_06b = enrich_context(obs_06b, hardware_profile=hw_06b)
        self.assertEqual(ctx_06b["derived_ratios"]["hardware_target_chunk"], 4096)
        self.assertTrue(ctx_06b["derived_ratios"]["current_chunk_below_slo"])

    def test_token_itl_p99_severity_gain_under_heavy_ttft_breach(self):
        # Simulate Qwen3-4B: heavy ttft breach dilutes total hypot severity, but ITL P99 drops 231ms -> 141ms (-39%)
        old_s = _score(token=(60, 1000), ttft=(30, 100), j=3.5, joint_slo=0.30)
        new_s = _score(token=(45, 1000), ttft=(30, 100), j=3.4, joint_slo=0.36)
        dec = decide(old_s, new_s, old_itl_p99=231.0, new_itl_p99=141.0, slo_ms=100.0)
        self.assertEqual(dec, "severity_gain")

        # Must still reject if Joint SLO regresses
        new_bad = _score(token=(45, 1000), ttft=(30, 100), j=3.4, joint_slo=0.22)
        dec_bad = decide(old_s, new_bad, old_itl_p99=231.0, new_itl_p99=141.0, slo_ms=100.0)
        self.assertEqual(dec_bad, "still_breached")


if __name__ == "__main__":
    unittest.main()
