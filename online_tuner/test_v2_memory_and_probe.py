"""Tests for online_tuner2: SYSTEM_V3 enrichment, multi-attempt episode memory, Watchdog rollback logging, and async Dream."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .agent import ACTIONS, DEFAULT, Agent
from .controller import Controller
from .deb import Score
from .dream import DreamAgent
from .memory import MemoryStore, compute_hw_fingerprint


def _view(parts, phi, *, itl_p99=50.0, ttft_p95=0.5, j2=0.4, waiting=1.0, token_bad=0, token_n=500):
    counts = {"token": (token_bad, token_n), "ttft": (0, 50), "ret": (0, 50)}
    score = Score(counts=counts, j=j2)
    e = dict(
        j2=j2,
        itl_p99=itl_p99,
        ttft_p50=ttft_p95 * 0.4,
        ttft_p95=ttft_p95,
        tpot_ms=30.0,
        waiting=waiting,
        waiting_peak=int(waiting * 2 + 1),
        waiting_first=waiting * 0.8,
        waiting_last=waiting * 1.1,
        running=4.0,
        kv_usage=0.5,
        kv_peak=0.75,
        kv_evictable_tokens=2000.0,
        cache_hit_rate=0.12,
        cache_capture_gap=0.05,
        eviction_count=10,
        evicted_tokens=1000,
        retract=0,
        output_tps=150.0,
        mean_output=64.0,
        cv_output=0.3,
        completed_cohort=40,
        arrivals=50,
        counts=counts,
    )
    return dict(parts=parts, phi=phi, e=e, score=score, pending=[], frozen=[])


class FakeServer:
    def __init__(self):
        self.limits = dict(chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=2048)
        self.switches = []

    def switch(self, cfg):
        self.switches.append(dict(cfg))
        return {"success": True, "new_config": dict(cfg)}

    def alive(self):
        return True


class FakeIO:
    def __init__(self, server, views_by_label):
        self.server = server
        self.seconds = 2000.0
        self._now = 240.0
        self.obs = SimpleNamespace(slo_ms=60, requests={})
        self._views = dict(views_by_label)

    def now(self):
        return self._now

    def wait(self, target):
        self._now = max(self._now, float(target))

    def view(self, parts, asof=None):
        # Pop next scripted view from queue
        return self._views["queue"].pop(0) if self._views["queue"] else None


class OnlineTuner2MemoryTests(unittest.TestCase):
    def test_multi_attempt_watchdog_rollback_then_repair_and_async_dream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run1 = root / "run1"
            run1.mkdir()
            mem_dir = root / "memory"

            hw_profile = {
                "model": "Qwen/Qwen3-0.6B",
                "dtype": "float16",
                "tp_size": 1,
                "kv_pool_tokens": 8192,
                "cuda_graph_decode_enabled": False,
                "cuda_graph_prefill_enabled": False,
                "isolated_tpot_ms": 28.0,
                "prefill_ms_by_tokens": {"512": 62.0, "1024": 93.0, "2048": 150.0, "4096": 280.0},
            }
            phi = (1.1, 6.2, 0.5, 0.4, 0.35, 0.3)

            # Scripted views for 1 episode with Attempt 1 Watchdog rollback -> Attempt 2 repair commit:
            # 1. before (105s, breaching token guard)
            # 2-3. attempt 1 watch (2 consecutive 15s ITL disasters -> triggers Watchdog)
            # 4. recovery (30s after rollback -> recovered -> verdict = watchdog_reject; skips retry_recovery!)
            # 5-12. attempt 2 watch (8 healthy 15s windows)
            # 13. evaluate New1 (repaired!)
            # 14. evaluate Old (same base)
            # 15-16. symmetric tail checks (old_tail at +30s, new_tail at grace=0 with pending=0 -> early exit)
            v_before = _view(((135.0, 240.0),), phi, itl_p99=95.0, j2=0.8, waiting=2.0, token_bad=50, token_n=500)
            v_disaster1 = _view(((240.0, 255.0),), phi, itl_p99=160.0, j2=1.5, waiting=3.0, token_bad=80, token_n=200)
            v_disaster2 = _view(((255.0, 270.0),), phi, itl_p99=170.0, j2=1.6, waiting=3.0, token_bad=90, token_n=200)
            v_recov = _view(((270.0, 300.0),), phi, itl_p99=90.0, j2=0.75, waiting=1.8, token_bad=30, token_n=300)
            v_watch_ok = _view(((300.0, 315.0),), phi, itl_p99=45.0, j2=0.4, waiting=0.8, token_bad=1, token_n=200)
            v_repaired = _view(((315.0, 420.0),), phi, itl_p99=42.0, j2=0.35, waiting=0.5, token_bad=1, token_n=500)

            queue = [
                v_before,
                v_disaster1,
                v_disaster2,
                v_recov,
                *[v_watch_ok for _ in range(8)],
                v_repaired,
                v_before,
                v_before,
                v_repaired,
            ]
            srv = FakeServer()
            io = FakeIO(srv, {"queue": queue})
            agent = Agent("mock")
            ctl = Controller(
                io,
                agent,
                dict(DEFAULT),
                run1,
                memory_dir=mem_dir,
                dream_every=1,
                hardware_profile=hw_profile,
            )

            ctl.episode(((135.0, 240.0),), "guard:token")
            ctl.wait_for_dreams(timeout=10)

            # Verify episode recorded with BOTH Attempt 1 (watchdog_reject + rolled_back) and Attempt 2 (repair + commit)
            fp = compute_hw_fingerprint(hw_profile)
            store = MemoryStore(mem_dir, fp)
            eps = store.load_episodes()
            self.assertEqual(len(eps), 1)
            ep = eps[0]
            self.assertEqual(ep["episode_id"], "ep_001")
            self.assertEqual(ep["final_status"], "commit")
            self.assertEqual(len(ep["attempts"]), 2)

            a1, a2 = ep["attempts"]
            self.assertEqual(a1["outcome"]["verdict"], "watchdog_reject")
            self.assertTrue(a1["outcome"]["rolled_back"])
            self.assertIn("itl", a1["outcome"]["watchdog_signals"])
            self.assertTrue(a1["outcome"]["recovered_after_rollback"])
            self.assertEqual(a1["after"]["perf"]["itl_p99_ms"], 170.0)

            self.assertEqual(a2["outcome"]["verdict"], "repair")
            self.assertFalse(a2["outcome"]["rolled_back"])
            self.assertEqual(a2["after"]["perf"]["itl_p99_ms"], 42.0)

            # Verify async Dream produced MEMORY.md v1
            self.assertEqual(store.load_state()["dream_version"], 1)
            md = store.load_memory_md()
            self.assertIn("ep_001", md)
            self.assertIn("watchdog_reject", md)
            self.assertIn("repair", md)

            # Verify a SECOND run automatically loads memory_bundle + hardware_profile + derived_ratios
            run2 = root / "run2"
            run2.mkdir()
            io2 = FakeIO(FakeServer(), {"queue": [v_before]})
            ctl2 = Controller(
                io2,
                Agent("mock"),
                dict(DEFAULT),
                run2,
                memory_dir=mem_dir,
                hardware_profile=hw_profile,
            )
            ctl2.reason = "guard:token"
            prop, cand = ctl2.propose(v_before, [])
            self.assertIsNotNone(cand)
            agent_row = json.loads((run2 / "agent.jsonl").read_text(encoding="utf-8").splitlines()[0])
            inp = agent_row["input"]
            self.assertIn("hardware_profile", inp)
            self.assertIn("derived_ratios", inp)
            self.assertIn("memory_bundle", inp)
            self.assertEqual(inp["memory_bundle"]["dream_version"], 1)
            self.assertEqual(len(inp["memory_bundle"]["relevant_episodes"]), 1)
            rel0 = inp["memory_bundle"]["relevant_episodes"][0]
            self.assertEqual(len(rel0["attempts"]), 2)
            # Verify online relevant_episodes uses brief summary format (far smaller than compact_episode)
            self.assertNotIn("initial_before", rel0)
            self.assertIn("changed", rel0["attempts"][0])
            self.assertIn("verdict", rel0["attempts"][0])
            self.assertIn("j2", rel0["attempts"][0]["before"])
            self.assertLess(
                len(json.dumps(rel0, separators=(",", ":"))),
                len(json.dumps(MemoryStore.compact_episode(ep), separators=(",", ":"))) // 2,
            )

    def test_validate_rejects_duplicate_candidate_in_episode(self):
        from .agent import validate

        old = dict(DEFAULT)
        cand = dict(DEFAULT, schedule_policy="lpm")
        proposal = dict(
            bottleneck_diagnosis="test",
            rationale="test",
            candidate_config=cand,
            predicted_effects={"j2": "down"},
        )
        limits = dict(chunked_prefill_size=4096, max_prefill_tokens=16384, max_running_requests=2048)
        # First time succeeds
        self.assertEqual(validate(proposal, limits, [], old, tried=[]), cand)
        # Second time in same episode (present in tried) must raise ValueError
        with self.assertRaises(ValueError):
            validate(proposal, limits, [], old, tried=[cand])

    def test_validate_blocks_concurrency_cut_without_retract_or_itl_breach(self):
        from .agent import validate

        old = dict(DEFAULT, schedule_policy="hrrn", max_running_requests=128)
        cut_cand = dict(old, max_running_requests=64)
        policy_cand = dict(old, schedule_policy="lpm")
        cut_prop = dict(
            bottleneck_diagnosis="queue",
            rationale="cut concurrency",
            candidate_config=cut_cand,
            predicted_effects={"j2": "down"},
        )
        policy_prop = dict(
            bottleneck_diagnosis="queue",
            rationale="switch policy",
            candidate_config=policy_cand,
            predicted_effects={"j2": "down"},
        )
        limits = dict(chunked_prefill_size=4096, max_prefill_tokens=16384, max_running_requests=2048)

        # Pure TTFT queue overload (retract=0, token_breached=False): cutting concurrency MUST be rejected
        with self.assertRaisesRegex(ValueError, "max_running_requests"):
            validate(cut_prop, limits, [], old, retract=0, token_breached=False)
        # Non-capacity change under the same condition is allowed
        self.assertEqual(validate(policy_prop, limits, [], old, retract=0, token_breached=False), policy_cand)
        # Cutting concurrency IS allowed when active preemptions occur OR token/ITL guard is breached
        self.assertEqual(validate(cut_prop, limits, [], old, retract=1, token_breached=False), cut_cand)
        self.assertEqual(validate(cut_prop, limits, [], old, retract=0, token_breached=True), cut_cand)

    def test_pre_switch_old_refresh_records_both_windows_and_respects_last_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run1 = root / "run1"
            run1.mkdir()
            mem_dir = root / "memory"

            phi_trig = (1.22, 6.17, 0.54, 0.37, 0.23, 0.27)
            phi_fresh = (1.23, 6.20, 0.54, 0.37, 0.20, 0.27)  # mild drift < 1.5
            v_trig = _view(((275.0, 300.0),), phi_trig, j2=0.45, waiting=0.5)
            v_fresh = _view(((307.5, 332.5),), phi_fresh, j2=0.50, waiting=0.6)
            v_watch = _view(((332.5, 347.5),), phi_fresh, j2=0.35, waiting=0.4)
            v_new = _view(((337.5, 362.5),), phi_fresh, j2=0.30, waiting=0.3)

            seen_parts = []

            class TimedIO(FakeIO):
                def view(self, parts, asof=None):
                    seen_parts.append(parts)
                    return super().view(parts, asof)

            class SlowMockAgent(Agent):
                def __init__(self, io_ref, delay_s):
                    super().__init__("mock")
                    self._io_ref = io_ref
                    self._delay_s = delay_s

                def propose_online(self, obs, check_engine):
                    self._io_ref._now += self._delay_s
                    return super().propose_online(obs, check_engine)

            srv = FakeServer()
            # 1 before + 1 before_pre_switch + 2 watch (30s trial) + 1 eval new + 1 eval old + 2 grace=0
            io = TimedIO(srv, {"queue": [v_trig, v_fresh, v_watch, v_watch, v_new, v_fresh, v_fresh, v_new]})
            io._now = 300.0
            agent = SlowMockAgent(io, delay_s=32.5)
            store = MemoryStore(mem_dir, "default_hw")
            ctl = Controller(
                io,
                agent,
                dict(DEFAULT),
                run1,
                trial_seconds=30,
                guard_window=30,
                memory_store=store,
                dream_every=0,
            )
            ctl.episode(((275.0, 300.0),), "arrival_drift")

            # Verify pre-switch refresh queried ((307.5, 332.5),) and evaluate compared against it
            self.assertEqual(seen_parts[0], ((275.0, 300.0),))
            self.assertEqual(seen_parts[1], ((307.5, 332.5),))
            self.assertEqual(seen_parts[5], ((307.5, 332.5),))

            # Verify BOTH trigger window (initial_before) and refreshed baseline (attempt.before) are persisted
            ep = store.load_episodes()[0]
            self.assertEqual(ep["initial_before"]["window_s"], [[275.0, 300.0]])
            self.assertEqual(ep["attempts"][0]["before"]["window_s"], [[307.5, 332.5]])
            self.assertTrue(ep["attempts"][0]["timing"]["old_refreshed"])
            self.assertAlmostEqual(ep["attempts"][0]["timing"]["propose_latency_s"], 32.5)

            # Verify last_switch + settle_seconds lower bound prevents cross-config contamination
            ctl.last_switch = 350.0
            io._now = 365.0  # only 10s past settle (355..365) < 0.8*25=20s -> must NOT refresh
            _, _, did_refresh = ctl._try_refresh_old_baseline(((275.0, 300.0),))
            self.assertFalse(did_refresh)

    def test_pre_switch_self_heal_skips_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v_breach = _view(((275.0, 300.0),), (1.2, 6.2, 0.5, 0.4, 0.2, 0.3), itl_p99=90.0, j2=1.5, token_bad=50, token_n=500)
            v_healed = _view(((295.0, 320.0),), (1.1, 6.2, 0.5, 0.4, 0.2, 0.3), itl_p99=42.0, j2=0.3, token_bad=0, token_n=500)

            class SlowMockAgent(Agent):
                def __init__(self, io_ref):
                    super().__init__("mock")
                    self._io_ref = io_ref

                def propose_online(self, obs, check_engine):
                    self._io_ref._now += 20.0
                    return super().propose_online(obs, check_engine)

            srv = FakeServer()
            io = FakeIO(srv, {"queue": [v_breach, v_healed]})
            io._now = 300.0
            ctl = Controller(io, SlowMockAgent(io), dict(DEFAULT), root, trial_seconds=30, guard_window=30)
            ctl.episode(((275.0, 300.0),), "guard:token")
            self.assertEqual(srv.switches, [])
            evs = [json.loads(l)["event"] for l in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertIn("pre_switch_self_healed", evs)
            self.assertIn("self_healed", evs)

    def test_pre_switch_stale_proposal_reproposes_once_with_fresh_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phi_old = (1.2, 6.2, 0.5, 0.4, 0.23, 0.27)
            phi_drifted = (2.8, 6.2, 0.5, 0.4, 0.08, 0.27)  # norm >> 1.5
            v_trig = _view(((275.0, 300.0),), phi_old, j2=0.45)
            v_drifted = _view(((305.0, 330.0),), phi_drifted, j2=0.80)
            v_after_re = _view(((315.0, 340.0),), phi_drifted, j2=0.82)
            v_watch = _view(((340.0, 355.0),), phi_drifted, j2=0.50)
            v_new = _view(((345.0, 370.0),), phi_drifted, j2=0.45)

            propose_phis = []

            class SlowCountingAgent(Agent):
                def __init__(self, io_ref):
                    super().__init__("mock")
                    self._io_ref = io_ref

                def propose_online(self, obs, check_engine):
                    propose_phis.append(tuple(obs["W_6d"]))
                    self._io_ref._now += 30.0 if len(propose_phis) == 1 else 10.0
                    return super().propose_online(obs, check_engine)

            srv = FakeServer()
            # before + pre_switch(drifted) + pre_switch_after_repropose + 2 watch + eval new + eval old + 2 grace
            io = FakeIO(
                srv,
                {"queue": [v_trig, v_drifted, v_after_re, v_watch, v_watch, v_new, v_after_re, v_after_re, v_new]},
            )
            io._now = 300.0
            store2 = MemoryStore(root / "mem", "default_hw")
            ctl = Controller(
                io,
                SlowCountingAgent(io),
                dict(DEFAULT),
                root,
                trial_seconds=30,
                guard_window=30,
                memory_store=store2,
                dream_every=0,
            )
            ctl.episode(((275.0, 300.0),), "arrival_drift")
            self.assertEqual(len(propose_phis), 2)
            self.assertEqual(propose_phis[0], phi_old)
            self.assertEqual(propose_phis[1], phi_drifted)
            evs = [json.loads(l)["event"] for l in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertIn("stale_proposal", evs)
            ep = store2.load_episodes()[0]
            self.assertTrue(ep["attempts"][0]["timing"]["reproposed_on_stale"])
            self.assertIn("decision_before", ep["attempts"][0])

    def test_short_window_watchdog_uses_dynamic_duration_and_queue_slope(self):
        from .controller import disaster

        phi = (1.1, 6.2, 0.5, 0.4, 0.3, 0.3)
        # 25s baseline with 4 retracts -> rate 0.16/s, 3x = 0.48/s (> 3/15 = 0.20/s).
        # Old hardcoded /105 bug would compute 3*4/105=0.114/s and falsely trigger at 5/15=0.33/s!
        base_25s = _view(((100.0, 125.0),), phi, itl_p99=50.0, j2=0.5, waiting=2.0)
        base_25s["e"]["retract"] = 4
        watch_15s = _view(((125.0, 140.0),), phi, itl_p99=50.0, j2=0.5, waiting=2.0)
        watch_15s["e"]["retract"] = 5  # 0.333/s < 0.48/s -> NOT a disaster
        self.assertNotIn("retract", disaster(base_25s, watch_15s, 60))
        watch_15s["e"]["retract"] = 8  # 0.533/s > 0.48/s -> disaster
        self.assertIn("retract", disaster(base_25s, watch_15s, 60))

        # Queue slope check: waiting <= 10 does not trigger; waiting > 10 with steep slope triggers
        w_low = _view(((125.0, 140.0),), phi, itl_p99=50.0, j2=0.5, waiting=8.0)
        w_low["e"].update(waiting_first=2.0, waiting_last=14.0)
        self.assertNotIn("waiting", disaster(base_25s, w_low, 60))
        w_high = _view(((125.0, 140.0),), phi, itl_p99=50.0, j2=0.5, waiting=15.0)
        w_high["e"].update(waiting_first=5.0, waiting_last=20.0)  # slope = 15 / 10 = 1.5 > 0.5
        self.assertIn("waiting", disaster(base_25s, w_high, 60))

    def test_symmetric_fixed_horizon_evaluate_locks_old_asof_and_early_exits_new(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            phi = (1.1, 6.2, 0.5, 0.4, 0.3, 0.3)
            v_old = _view(((275.0, 300.0),), phi, itl_p99=50.0, j2=1.0, waiting=1.0)
            v_new = _view(((305.0, 330.0),), phi, itl_p99=50.0, j2=1.05, waiting=1.0)
            asof_log = []

            class RecordingIO(FakeIO):
                def view(self, parts, asof=None):
                    asof_log.append((parts, asof))
                    return v_old if parts == ((275.0, 300.0),) else v_new

            srv = FakeServer()
            io = RecordingIO(srv, {})
            io._now = 330.0
            ctl = Controller(io, Agent("mock"), dict(DEFAULT), root, trial_seconds=30, guard_window=30)
            cand = dict(DEFAULT, schedule_policy="hrrn")
            decision, o, n = ctl.evaluate(((275.0, 300.0),), ((305.0, 330.0),), dict(DEFAULT), cand)
            self.assertEqual(decision, "non_degraded")
            # old_tail locked at old_close + 10 = 310.0; new_tail exited early at grace=0 (asof=330.0)
            self.assertIn((((275.0, 300.0),), 310.0), asof_log)
            self.assertIn((((305.0, 330.0),), 330.0), asof_log)
            self.assertNotIn((((305.0, 330.0),), 340.0), asof_log)

    def test_hold_directional_persistent_shift_ignores_reversing_jitter(self):
        from .controller import persistent_shift

        up = (1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
        down = (-1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
        aligned = (1.2, 0.3, 0.0, 0.0, 0.0, 0.0)
        self.assertFalse(persistent_shift(up, down))
        self.assertTrue(persistent_shift(up, aligned))

    def test_accepted_drift_zero_cooldown_handoff_and_trial_end_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            phi_old = (0.5, 6.0, 0.5, 0.4, 0.2, 0.2)
            phi_new = (2.5, 6.0, 0.5, 0.4, 0.2, 0.2)  # severe drift norm >> 2.0
            v_old = _view(((275.0, 300.0),), phi_old, itl_p99=50.0, j2=0.8, waiting=1.0)
            v_watch = _view(((300.0, 315.0),), phi_new, itl_p99=50.0, j2=0.75, waiting=1.0)
            v_new = _view(((305.0, 330.0),), phi_new, itl_p99=48.0, j2=0.7, waiting=0.8)
            srv = FakeServer()
            io = FakeIO(srv, {"queue": [v_old, v_watch, v_watch, v_new, v_old]})
            io._now = 300.0
            ctl = Controller(io, Agent("mock"), dict(DEFAULT), root, trial_seconds=30, guard_window=30)
            ctl.cool_until = 999.0
            ctl.hold_until = 999.0
            # Propose low-risk schedule_policy change (passes 3-gate accepted_drift check)
            ctl.propose = lambda base, fb: (
                dict(bottleneck_diagnosis="drift", predicted_effects={"j2": "down"}, rationale="switch"),
                dict(DEFAULT, schedule_policy="hrrn"),
            )
            trial_end = ctl.episode(((275.0, 300.0),), "arrival_drift")
            self.assertEqual(trial_end, 330.0)
            self.assertEqual(ctl.cool_until, 0)
            self.assertEqual(ctl.hold_until, 0)
            self.assertEqual(ctl.current["schedule_policy"], "hrrn")
            self.assertIsNotNone(ctl.prev_shift)

    def test_memory_retrieve_threshold_dist_slim_and_dream_still_breached_prompt(self):
        from .dream import DREAM_SYSTEM
        from .memory import (
            DEFAULT_MAX_RETRIEVE_DIST,
            DEFAULT_RETRIEVE_K,
            MAX_MEMORY_CHARS,
            MAX_MEMORY_LINES,
        )

        self.assertEqual(DEFAULT_RETRIEVE_K, 2)
        self.assertAlmostEqual(DEFAULT_MAX_RETRIEVE_DIST, 1.75)
        self.assertEqual(MAX_MEMORY_LINES, 80)
        self.assertEqual(MAX_MEMORY_CHARS, 3200)
        self.assertIn("still_breached", DREAM_SYSTEM)
        self.assertIn("NEVER turn `keep`, `inconclusive`, or `still_breached`", DREAM_SYSTEM)

        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp, "hw_test")
            phi_q = (2.6, 8.4, 0.53, 0.02, 0.92, 0.69)
            phi_close1 = (2.62, 8.40, 0.53, 0.02, 0.92, 0.69)   # dist ~ 0.05
            phi_close2 = (2.90, 8.40, 0.55, 0.02, 0.90, 0.69)   # dist ~ 0.76
            phi_close3 = (3.10, 8.40, 0.58, 0.02, 0.88, 0.69)   # dist ~ 1.31
            phi_far = (1.1, 5.8, 0.50, 0.10, 0.0, 0.0)          # dist >> 1.75

            def _mk_ep(phi, status="commit"):
                return {
                    "trigger": "guard:token",
                    "slo_ms": 100,
                    "initial_before": {"W_6d": list(phi), "workload": {"rps": 13.0, "mean_input_tokens": 4400.0, "prefix_reuse": 0.92}},
                    "attempts": [
                        {
                            "attempt": 1,
                            "action": {"changed": {"schedule_policy": ["hrrn", "lpm"]}},
                            "before": {
                                "workload": {"rps": 13.0, "mean_input_tokens": 4400.0, "prefix_reuse": 0.92},
                                "perf": {"j2": 1.2, "waiting_avg": 5.0, "ttft_p95_ms": 900.0, "itl_p99_ms": 110.0, "kv_peak": 0.98, "kv_hit_pct": 55.0},
                            },
                            "after": {
                                "workload": {"rps": 13.1, "mean_input_tokens": 4410.0, "prefix_reuse": 0.92},
                                "perf": {"j2": 0.4, "waiting_avg": 1.0, "ttft_p95_ms": 300.0, "itl_p99_ms": 60.0, "kv_peak": 0.88, "kv_hit_pct": 85.0},
                            },
                            "outcome": {"verdict": "repair", "accepted": True},
                        }
                    ],
                    "final_status": status,
                }

            store.append_episode(_mk_ep(phi_far))
            store.append_episode(_mk_ep(phi_close3))
            store.append_episode(_mk_ep(phi_close1))
            store.append_episode(_mk_ep(phi_close2))

            # Query near phi_q: should return at most k=2 sorted closest first, all <= 1.75, with dist attached
            rel = store.retrieve_similar(phi_q)
            self.assertEqual(len(rel), 2)
            self.assertEqual(rel[0]["episode_id"], "ep_003")
            self.assertEqual(rel[1]["episode_id"], "ep_004")
            self.assertIn("dist", rel[0])
            self.assertLessEqual(rel[0]["dist"], rel[1]["dist"])
            self.assertLessEqual(rel[1]["dist"], 1.75)
            # Slimmed brief_episode: before keeps workload, after drops redundant workload
            self.assertIn("rps", rel[0]["attempts"][0]["before"])
            self.assertNotIn("rps", rel[0]["attempts"][0]["after"])
            self.assertIn("j2", rel[0]["attempts"][0]["after"])

            # Query completely unrelated regime: should return [] (not leak distant episodes)
            phi_alien = (0.0, 4.0, 0.1, 0.9, 0.0, 0.0)
            self.assertEqual(store.retrieve_similar(phi_alien), [])
            # With MEMORY.md present, bundle still loads MEMORY.md with empty relevant_episodes
            store.save_memory_md("# Test Memory\n- rule 1", processed_count=4)
            bundle = store.load_context_bundle(phi_alien)
            self.assertIsNotNone(bundle)
            self.assertEqual(bundle["relevant_episodes"], [])
            self.assertIn("rule 1", bundle["memory_md"])


if __name__ == "__main__":
    unittest.main()
