from array import array
import json
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from .agent import Agent, DEFAULT, History, effects, validate
from .controller import Controller, Watchdog, comparable, disaster, persistent_shift, recovered, settled
from .deb import ACCEPT, Score, decide
from .observation import Observation, PrefixHistory, TOKEN_BYTES, cosine, pooled, shift, unique_hot_tokens
from .traffic import EngineError


def score(token=0, ttft=0, ret=0, j=1, n=10000, **kwargs):
    return Score({"token": (token, n), "ttft": (ttft, n), "ret": (ret, n)}, j, **kwargs)


def view(s=None, coord=0, waiting=0):
    s = s or score()
    e = dict(
        j2=s.j,
        itl_p99=90.0,
        mean_output=96.0,
        cv_output=0.2,
        completed_cohort=100,
        arrivals=100,
        waiting=waiting,
        waiting_first=waiting,
        waiting_last=waiting,
        retract=0,
        eviction_count=1,
        cache_hit_rate=0.4,
    )
    return dict(phi=(coord, 0, 0, 0, 0, 0), score=s, e=e, pending=[], frozen=[])


class ObservationTests(unittest.TestCase):
    def test_prefix_matches_full_trie_on_split_expire_and_duplicates(self):
        rng = random.Random(19)
        p = PrefixHistory(capacity=16)
        history = []
        for t in range(0, 1400, 7):
            ids = tuple(rng.randrange(3) for _ in range(rng.randrange(1, 9)))
            history = [(at, row) for at, row in history if at >= t - 300]
            paths = Counter(
                row[:i] for _, row in history for i in range(1, len(row) + 1)
            )
            matched_len = sum(ids[:i] in paths for i in range(1, len(ids) + 1))
            self.assertEqual(
                p.arrive(t, ids),
                array("I", ids[:matched_len]).tobytes(),
            )
            history.append((t, ids))

    def test_unique_hot_tokens_ignores_stale_previous_phase_prefixes(self):
        store = Observation(capacity=64)
        # Phase 1 (t=10..20): heavy shared 32-token prefix
        hot_p = list(range(100, 132))
        for i in range(4):
            r = store.arrive(f"a{i}", 10 + i, hot_p + [500 + i])
            store.admitted[f"a{i}"] = 10 + i
            r.times = [10 + i + 0.1, 10 + i + 0.2]
            r.end = 10 + i + 0.2
            r.out = 2
        v1 = store.view(((0, 30),), 30)
        self.assertEqual(v1["unique_hot_tokens"], 32)
        self.assertGreater(v1["phi"][5], 0.0)
        # Phase 2 (t=40..50, still inside 300s PrefixHistory!): zero shared prefixes
        for i in range(4):
            r = store.arrive(f"b{i}", 40 + i, [9000 + i * 50 + j for j in range(10)])
            store.admitted[f"b{i}"] = 40 + i
            r.times = [40 + i + 0.1, 40 + i + 0.2]
            r.end = 40 + i + 0.2
            r.out = 2
        v2 = store.view(((35, 55),), 55)
        self.assertEqual(v2["unique_hot_tokens"], 0)
        self.assertEqual(v2["phi"][5], 0.0)
        self.assertIsNotNone(v2["e"]["ttft_p99"])
        self.assertIsNotNone(v2["e"]["ttft_max"])

    def test_pooled_intervals_keep_their_own_iats_and_censored_cohort(self):
        store = Observation(capacity=16)
        for i, t in enumerate([1, 2, 3, 11, 12, 13, 21, 22, 23]):
            r = store.arrive(str(i), t, [10, 10, i])
            store.admitted[str(i)] = t
            r.times = [t + 0.5, t + 0.7]
            r.end = t + 0.7
            r.out = 2
        r.times = [40]
        r.end = 40
        r.out = 1
        parts = pooled(((0, 5),), ((20, 25),))
        v = store.view(parts, 25)
        self.assertEqual(v["score"].counts["ttft"][1], 6)
        self.assertEqual(v["score"].pending, 1)
        self.assertEqual(v["pending"], ["8"])
        self.assertAlmostEqual(v["phi"][0], math.log(0.6))
        self.assertAlmostEqual(v["phi"][2], 0)
        self.assertAlmostEqual(v["phi"][4], 10 / 18)
        later = store.view(parts, 41)
        self.assertEqual(later["frozen"], ["8"])
        self.assertEqual(later["pending"], [])
        self.assertEqual(later["e"]["completed_cohort"], 6)
        self.assertGreater(later["score"].j, v["score"].j)
        self.assertAlmostEqual(cosine(shift(v["phi"], later["phi"]), (1,) * 6), 0)


class DebTests(unittest.TestCase):
    def test_layers_and_d_boundary(self):
        self.assertEqual(decide(score(token=400), score()), "repair")
        self.assertEqual(decide(score(), score(ret=500)), "new_breach")
        self.assertEqual(decide(score(), score(j=0.9)), "gain")
        self.assertEqual(decide(score(), score(j=0.91)), "keep")
        self.assertEqual(
            decide(
                score(token=117, ttft=9810, j=14.705, n=10000),
                score(token=104, ttft=9810, j=16.929),
            ),
            "still_breached",
        )
        self.assertEqual(
            decide(score(ttft=10000, j=120), score(ttft=10000, j=50)), "severity_gain"
        )
        self.assertEqual(
            decide(score(ttft=10000, j=50), score(ttft=10000, j=120)), "still_breached"
        )

    def test_non_degradation_gate_110_and_boundaries(self):
        # Healthy old -> gain / non_degraded (<= 1.10x or +0.05) / degraded (> ceiling)
        self.assertEqual(decide(score(j=1.0), score(j=0.85), non_degradation=True, j_tol=1.10), "gain")
        self.assertEqual(decide(score(j=1.0), score(j=1.05), non_degradation=True, j_tol=1.10), "non_degraded")
        self.assertEqual(decide(score(j=1.0), score(j=1.10), non_degradation=True, j_tol=1.10), "non_degraded")
        self.assertEqual(decide(score(j=1.0), score(j=1.11), non_degradation=True, j_tol=1.10), "degraded")
        # Tiny baseline J2 uses j_abs_tol=0.05 floor so 80ms->120ms isn't false degraded, 80ms->250ms is
        self.assertEqual(decide(score(j=0.08), score(j=0.12), non_degradation=True, j_tol=1.10, j_abs_tol=0.05), "non_degraded")
        self.assertEqual(decide(score(j=0.08), score(j=0.25), non_degradation=True, j_tol=1.10, j_abs_tol=0.05), "degraded")
        # Guard violations still rejected strictly
        self.assertEqual(decide(score(j=1.0), score(ret=500, j=0.9), non_degradation=True, j_tol=1.10), "new_breach")
        self.assertEqual(decide(score(token=400, j=1.0), score(token=400, j=1.0), non_degradation=True, j_tol=1.10), "still_breached")

    def test_fixed_horizon_empty_exposure_returns_inconclusive(self):
        empty = Score({"token": (0, 0), "ttft": (0, 100), "ret": (0, 100)}, 1.0)
        self.assertEqual(decide(empty, score()), "inconclusive")
        self.assertEqual(decide(score(), empty), "inconclusive")
        self.assertEqual(
            decide(score(ttft=10000, j=50), score(ttft=10000, j=20, pending=1)),
            "severity_gain",
        )

    def test_relative_j2_change_amplitude_gating(self):
        # 1) Token repair with severe J2 regression (> max(1.25*old, old+0.20)) -> j2_regression
        self.assertEqual(
            decide(score(token=350, j=1.73), score(token=50, j=2.73)),
            "j2_regression",
        )
        self.assertEqual(
            decide(score(token=280, j=0.53), score(token=75, j=0.76)),
            "j2_regression",
        )
        # 2) Token repair with mild/improving J2 -> repair
        self.assertEqual(
            decide(score(token=350, j=1.73), score(token=50, j=1.90)),
            "repair",
        )
        self.assertEqual(
            decide(score(token=260, j=0.49), score(token=80, j=0.33)),
            "repair",
        )
        # 3) Severity gain blocked when J2 regresses >25% (even if ITL count drops >40%)
        self.assertEqual(
            decide(score(token=350, j=1.73), score(token=210, j=2.73)),
            "still_breached",
        )
        # 4) Sub-2.0 TTFT breach earns severity_gain on >=20% relative J2 drop (no J2>2.0 cliff!)
        self.assertEqual(
            decide(score(ttft=800, j=1.60), score(ttft=800, j=1.20)),
            "severity_gain",
        )
        # 5) Introducing a brand-new guard breach while already breached -> new_breach
        self.assertEqual(
            decide(score(token=350, j=1.0), score(token=200, ttft=800, j=1.1)),
            "new_breach",
        )


class ControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.t = 240.0
        self.io = Mock()
        self.io.obs.slo_ms = 120
        self.io.seconds = 1440
        self.io.now.side_effect = lambda: self.t
        self.io.wait.side_effect = lambda t: setattr(self, "t", max(self.t, t))
        self.io.server.limits = {}
        self.io.server.switch.return_value = {}
        self.io.view.side_effect = lambda *_: view()
        self.ctl = Controller(self.io, Agent("mock"), DEFAULT, self.root)
        self.ctl.anchor = (0,) * 6

    def test_two_distinct_guard_windows_and_entry_windows(self):
        self.t = 0
        self.io.seconds = 900
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *unused: (
                view(score(token=400)) if label == "guard" else view()
            )
        )
        self.ctl.episode = Mock()
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((135, 240),), "guard:token")
        )
        self.ctl.prev_flags = set()
        self.ctl.prev_shift = None
        self.ctl.anchor = (0,) * 6
        self.ctl.episode.reset_mock()
        self.t = 0
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *unused: view(
                coord=1 if parts[-1][1] >= 360 else 0
            )
        )
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((435, 540),), "arrival_drift")
        )

    def test_persistent_watchdog_requires_same_condition_in_both_windows(self):
        baseline = view()
        current = view()
        current["e"]["itl_p99"] = 300
        self.ctl.view = Mock(side_effect=[view(), current, current])
        with self.assertRaises(Watchdog):
            self.ctl.block(DEFAULT, baseline, "New1")
        self.assertEqual(self.t, 285)

    def test_retry_requires_fresh_old_after_divergence(self):
        unsettled = view(waiting=10)
        unsettled["e"].update(waiting_first=1, waiting_last=20)
        blocks = []

        def block(config, base, label):
            blocks.append(label)
            self.t += 120
            return ((self.t - 105, self.t),)

        self.ctl.block = block
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *args: (
                unsettled if label == "retry_recovery" else view()
            )
        )
        self.ctl.evaluate = Mock(
            side_effect=[("keep", view(), view()), ("gain", view(), view())]
        )
        self.ctl.episode(((135, 240),), "arrival_drift")
        self.assertEqual(blocks, ["New1", "Old-refresh", "New1"])

        # Breached baseline skips Old-refresh even when retry_recovery is unsettled
        blocks.clear()
        breached_base = view(score(token=500))
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *args: (
                breached_base
                if label == "before"
                else unsettled if label == "retry_recovery" else view()
            )
        )
        self.ctl.evaluate = Mock(
            side_effect=[("still_breached", breached_base, view()), ("repair", breached_base, view())]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        self.assertEqual(blocks, ["New1", "New1"])

    def test_agent_protocol_with_no_external_service(self):
        import os

        expected = {
            "bottleneck_diagnosis": "decode",
            "candidate_config": DEFAULT,
            "predicted_effects": {"itl_p99": "down"},
            "rationale": "chunk size",
        }
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(expected)}}]
        }
        with patch.dict(
            os.environ,
            OPENAI_API_KEY="dummy",
            OPENAI_BASE_URL="http://example.invalid/v1",
        ), patch("requests.post", return_value=response) as transport:
            result = Agent("gpt", "test-model").propose({"current": DEFAULT})
        self.assertEqual(result, expected)
        self.assertEqual(
            transport.call_args.args, ("http://example.invalid/v1/chat/completions",)
        )
        kwargs = transport.call_args.kwargs
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer dummy")
        self.assertEqual(kwargs["json"]["model"], "test-model")
        self.assertEqual(kwargs["json"]["response_format"], {"type": "json_object"})
        response.raise_for_status.assert_called_once_with()

    def test_history_slo_filter_nearest_and_blacklist(self):
        for x, slo in [(1, 120), (0.3, 120), (0, 60)]:
            self.ctl.history.record(dict(W_6d=[x] * 6, slo_profile=slo))
        self.assertEqual(self.ctl.history.nearest([0] * 6, 120, 1)[0]["W_6d"][0], 0.3)
        prop = Agent("mock").propose(dict(W_6d=[0] * 6, current=DEFAULT, reflection=[]))
        c = validate(prop, {}, [], DEFAULT)
        self.ctl.history.block(c, "allocation failure")
        with self.assertRaisesRegex(ValueError, "blacklist"):
            validate(prop, {}, History(self.root, mode="mock").blocked, DEFAULT)
        prop["candidate_config"]["max_running_requests"] = True
        with self.assertRaises(ValueError):
            validate(prop, {}, [], DEFAULT)
        _, matched, verified = effects(
            {"j2": 2}, {"j2": 1}, {"j2": "down", "retract": "down"}
        )
        self.assertTrue(matched["j2"])
        self.assertIsNone(verified)

    def test_retry_then_commit_and_anchor_only_on_evidence(self):
        self.ctl.evaluate = Mock(
            side_effect=[
                ("keep", view(), view()),
                ("gain", view(), view(score(j=0.7), 0.01)),
            ]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        self.assertEqual(
            [r["verdict"] for r in self.ctl.history.rows], ["keep", "gain"]
        )
        self.assertEqual(
            [
                x.args[0]["chunked_prefill_size"]
                for x in self.io.server.switch.call_args_list
            ],
            [1024, 4096, 512],
        )
        self.assertEqual(self.ctl.anchor[0], 0.01)
        self.ctl.exit("inconclusive", view(coord=8))
        self.assertEqual(self.ctl.anchor[0], 0.01)
        self.ctl.exit("budget_exhausted", view(score(token=500), 0.02))
        self.assertEqual(self.ctl.anchor[0], 0.02)
        self.assertGreater(self.ctl.hold_until, self.t)

    def test_watchdog_recovery_and_attribution(self):
        self.assertFalse(disaster(view(), view(), 120))
        bad = view(waiting=30)
        bad["e"].update(waiting_first=2, waiting_last=50)
        self.assertIn("waiting", disaster(view(), bad, 120))
        self.assertFalse(recovered(view(), bad))
        persistent_itl = view()
        persistent_itl["e"]["itl_p99"] = 350
        for recovery, expected in [
            (view(), "watchdog_reject"),
            (bad, "inconclusive"),
            (persistent_itl, "inconclusive"),
        ]:
            self.ctl.block = Mock(side_effect=Watchdog(view(), {"itl"}))
            self.ctl.view = Mock(
                side_effect=lambda parts, label, *args: (
                    recovery if label == "recovery" else view()
                )
            )
            self.ctl.propose = Mock(
                side_effect=[
                    (
                        dict(predicted_effects={}, bottleneck_diagnosis="queue"),
                        DEFAULT | {"chunked_prefill_size": 512},
                    ),
                    (None, None),
                ]
            )
            self.ctl.episode(((135, 240),), "guard")
            self.assertEqual(self.ctl.history.rows[-1]["verdict"], expected)

    def test_mild_jitter_scores_directly_and_severe_drift_accepts_safe_candidate(self):
        old = ((0, 95),)
        first = ((100, 205),)
        self.ctl.block = Mock()

        # Mild intra-regime jitter (norm < 2.0): scores directly with zero switchback/ABA
        self.ctl.view = lambda parts, *_: (
            view(score(j=0.5), coord=0.12) if parts == first else view(coord=0.0)
        )
        self.assertEqual(
            self.ctl.evaluate(
                old, first, DEFAULT, DEFAULT | {"chunked_prefill_size": 1024}
            )[0],
            "gain",
        )
        self.ctl.block.assert_not_called()

        # Severe drift with low-risk policy change and non-degraded healthy trial window -> accepted_drift
        self.ctl.view = lambda parts, *_: (
            view(score(j=0.9), coord=1.0) if parts == first else view(coord=0.0)
        )
        for switchback in (False, True):
            self.ctl.switchback = switchback
            self.assertEqual(
                self.ctl.evaluate(
                    old, first, DEFAULT, DEFAULT | {"schedule_policy": "hrrn"}
                )[0],
                "accepted_drift",
            )
        self.ctl.block.assert_not_called()

    def test_severe_drift_blocks_risky_capacity_cuts_and_unmitigated_breaches(self):
        old = ((0, 95),)
        first = ((100, 205),)
        self.ctl.block = Mock()

        # 1) Risky capacity/throughput cuts under severe drift must NOT accepted_drift -> inconclusive (rollback)
        self.ctl.view = lambda parts, *_: (
            view(score(j=0.5), coord=1.0) if parts == first else view(coord=0.0)
        )
        for risky in (
            DEFAULT | {"max_running_requests": 1024},
            DEFAULT | {"chunked_prefill_size": 1024},
            DEFAULT | {"max_prefill_tokens": 8192},
            DEFAULT | {"enable_mixed_chunk": False},
        ):
            self.assertEqual(
                self.ctl.evaluate(old, first, DEFAULT, risky)[0],
                "inconclusive",
            )

        # 2) Low-risk policy change that has an unmitigated guard breach during trial -> inconclusive (rollback)
        safe_cand = DEFAULT | {"schedule_policy": "hrrn"}
        # 2a) Old healthy, new breached
        self.ctl.view = lambda parts, *_: (
            view(score(token=500, j=0.7), coord=1.0) if parts == first else view(coord=0.0)
        )
        self.assertEqual(
            self.ctl.evaluate(old, first, DEFAULT, safe_cand)[0],
            "inconclusive",
        )
        # 2b) Old breached, new still breached without >=20% severity reduction
        self.ctl.view = lambda parts, *_: (
            view(score(ttft=10000, j=95), coord=1.0)
            if parts == first
            else view(score(ttft=10000, j=100), coord=0.0)
        )
        self.assertEqual(
            self.ctl.evaluate(old, first, DEFAULT, safe_cand)[0],
            "inconclusive",
        )
        # 2c) Old breached, new still breached BUT severity reduced >= 20% with low-risk policy -> allowed
        self.ctl.view = lambda parts, *_: (
            view(score(ttft=10000, j=50), coord=1.0)
            if parts == first
            else view(score(ttft=10000, j=120), coord=0.0)
        )
        self.assertEqual(
            self.ctl.evaluate(old, first, DEFAULT, safe_cand)[0],
            "accepted_drift",
        )
        # 3) Severe J2 degradation (> max(1.25*old, old+0.15)) under severe drift -> inconclusive (rollback), even if guards pass
        self.ctl.view = lambda parts, *_: (
            view(score(j=1.069), coord=1.0)
            if parts == first
            else view(score(j=0.441), coord=0.0)
        )
        self.assertEqual(
            self.ctl.evaluate(old, first, DEFAULT, safe_cand)[0],
            "inconclusive",
        )
        self.ctl.block.assert_not_called()

    def test_drift_accepts_online_and_later_guard_starts_new_episode(self):
        candidate = DEFAULT | {"schedule_policy": "hrrn"}
        clean_new = view(score(j=0.7), coord=1.0)
        later_breach = view(score(token=500, j=0.7), coord=1.0)
        self.ctl.propose = Mock(return_value=(
            dict(predicted_effects={"j2": "down"}, bottleneck_diagnosis="queue"),
            candidate,
        ))
        self.ctl.view = Mock(side_effect=lambda parts, label, *args: (
            clean_new if label == "trial"
            else later_breach if label in ("guard", "entry")
            else view()
        ))
        self.ctl._record_memory_episode = Mock()
        self.ctl.hold_until = 900
        self.ctl.hold_baseline = later_breach
        self.ctl.episode(((135, 240),), "arrival_drift")

        self.assertEqual(self.ctl.current, candidate)
        self.io.server.switch.assert_called_once_with(candidate)
        # Zero-cooldown accepted_drift preserves prior anchor so post-drift tracking stays active
        self.assertEqual(self.ctl.anchor, (0,) * 6)
        self.assertEqual(self.ctl.cool_until, 0)
        self.assertEqual(self.ctl.hold_until, 0)
        record = self.ctl.history.rows[-1]
        self.assertEqual(record["verdict"], "accepted_drift")
        self.assertTrue(record["accepted"])
        self.assertIsNone(record["prediction_all_matched"])
        _, _, attempts, status = self.ctl._record_memory_episode.call_args.args
        self.assertEqual(status, "accepted_drift")
        self.assertFalse(attempts[0]["outcome"]["rolled_back"])

        start = self.t
        self.ctl.episode = Mock()
        self.ctl.steady(start)
        second_guard = start + 2 * self.ctl.guard_window
        span = self.ctl.trial_seconds - self.ctl.settle_seconds
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args,
            (((second_guard - span, second_guard),), "guard:token"),
        )
        self.io.server.switch.assert_called_once_with(candidate)

    def test_non_degraded_commits_and_degraded_rolls_back(self):
        # Controller defaults to non_degradation=True, j_degradation_tol=1.10
        cand1 = DEFAULT | {"schedule_policy": "hrrn"}
        cand2 = DEFAULT | {"schedule_policy": "lpm"}
        self.ctl.propose = Mock(
            side_effect=[
                (dict(predicted_effects={"j2": "down"}, bottleneck_diagnosis="queue"), cand1),
                (dict(predicted_effects={"j2": "down"}, bottleneck_diagnosis="queue"), cand2),
            ]
        )
        # Attempt 1: degraded (1.0 -> 1.25) -> rolled back; Attempt 2: non_degraded (1.0 -> 1.05) -> committed!
        v_old = view(score(j=1.0))
        v_deg = view(score(j=1.25))
        v_ok = view(score(j=1.05))
        self.ctl.view = Mock(
            side_effect=lambda parts, label, *args: (
                v_deg
                if (label in ("trial", "new_tail") and self.ctl.current == cand1)
                else v_ok
                if (label in ("trial", "new_tail") and self.ctl.current == cand2)
                else v_old
            )
        )
        self.ctl.episode(((135, 240),), "arrival_drift")
        self.assertEqual([r["verdict"] for r in self.ctl.history.rows], ["degraded", "non_degraded"])
        self.assertEqual(self.ctl.current, cand2)

    def test_optional_switchback_never_runs_aba_third_pass(self):
        old = ((0, 95),)
        first = ((100, 205),)
        middle = ((220, 325),)
        self.ctl.switchback = True
        self.ctl.block = Mock(side_effect=[middle])

        def read(parts, label, asof=None):
            return view(coord={old: 0.0, first: 0.25, middle: -0.01}[parts])

        self.ctl.view = read
        self.assertEqual(
            self.ctl.evaluate(
                old, first, DEFAULT, DEFAULT | {"chunked_prefill_size": 1024}
            )[0],
            "inconclusive",
        )
        # Only 1 Old-switchback block; ABA New2 is completely removed
        self.assertEqual(self.ctl.block.call_count, 1)

    def test_no_watchdog_keeps_engine_checks(self):
        self.ctl.watchdog = False
        self.ctl.view = Mock()
        self.ctl.block(DEFAULT, view(), "New1")
        self.ctl.view.assert_not_called()
        self.assertEqual(self.io.wait.call_count, 8)
        self.io.wait.side_effect = EngineError("engine down")
        with self.assertRaises(EngineError):
            self.ctl.block(DEFAULT, view(), "New1")

    def test_transient_backoff_retries_429_503_but_not_403_401(self):
        import requests

        agent = Agent("gpt")
        # 403 quota/forbidden must NOT retry (fixes upstream bug)
        for code in (401, 403):
            resp = requests.Response()
            resp.status_code = code
            with patch.object(
                agent, "_online_attempt", side_effect=requests.HTTPError(response=resp)
            ) as attempt:
                self.ctl.agent = agent
                self.ctl.reason = "test"
                self.assertEqual(self.ctl.propose(view(), []), (None, None))
                attempt.assert_called_once()

        # 429 & 503 ARE transient and retry with check_engine polling
        r429 = requests.Response()
        r429.status_code = 429
        r503 = requests.Response()
        r503.status_code = 503
        simulated = [0.0]

        def advance(sec):
            simulated[0] += sec

        watchdog = Mock()
        with (
            patch.object(
                agent,
                "_online_attempt",
                side_effect=[
                    requests.HTTPError(response=r429),
                    requests.HTTPError(response=r503),
                    {"ok": True},
                ],
            ) as attempt,
            patch("online_tuner.agent.time.monotonic", side_effect=lambda: simulated[0]),
            patch("online_tuner.agent.time.sleep", side_effect=advance),
        ):
            self.assertEqual(agent.propose_online({}, watchdog), {"ok": True})
            self.assertEqual(attempt.call_count, 3)
            self.assertGreaterEqual(watchdog.call_count, 70)

    def test_http_call_accounting_includes_failures(self):
        import requests

        calls = []
        agent = Agent("gpt", on_call=calls.append)
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 97, "completion_tokens": 18},
        }
        with patch("requests.post", side_effect=[requests.Timeout(), response]):
            with self.assertRaises(requests.Timeout):
                agent.propose({})
            agent.propose({})
        self.assertIsNone(calls[0]["prompt_tokens"])
        self.assertEqual(calls[1]["completion_tokens"], 18)
        self.assertEqual(calls[1]["prompt_tokens"], 97)
        self.assertTrue(all(r["latency_ms"] >= 0 for r in calls))

    def test_cache_eviction_activation_and_tier0_restart(self):
        v = view()
        v["e"]["eviction_count"] = 0
        self.ctl.view = Mock(return_value=v)
        self.assertEqual(
            self.ctl.evaluate(
                ((0, 105),),
                ((120, 225),),
                DEFAULT,
                DEFAULT | {"radix_eviction_policy": "lfu"},
            )[0],
            "inconclusive",
        )
        self.io.server.alive.return_value = False
        tried = DEFAULT | {"radix_eviction_policy": "lfu"}
        self.ctl.fault(tried, DEFAULT, "scheduler exited")
        self.io.server.restart.assert_called_once_with(DEFAULT)
        self.assertIn(tried, self.ctl.history.blocked)

    def test_failed_atomic_switch_blacklists_submitted_configuration(self):
        tried = DEFAULT | {"chunked_prefill_size": 512}
        draft = dict(predicted_effects={"j2": "down"}, bottleneck_diagnosis="queue")
        self.ctl.propose = Mock(return_value=(draft, tried))
        self.io.server.switch.side_effect = [RuntimeError("allocator error"), {}]
        self.io.server.alive.return_value = True
        self.ctl.episode(((135, 240),), "guard")
        self.assertEqual(self.ctl.history.blocked, [tried])
        self.assertEqual(self.ctl.history.rows[-1]["verdict"], "tier0")
        self.assertEqual(self.io.server.switch.call_args_list[-1].args, (DEFAULT,))
        self.assertEqual(self.ctl.anchor, (0,) * 6)

    def test_separate_run_recalls_trials_and_blacklist(self):
        state = self.root / "state"
        one, two = self.root / "one", self.root / "two"
        one.mkdir()
        two.mkdir()
        a = History(one, state, mode="gpt")
        row = {"W_6d": [1] * 6, "slo_profile": 120}
        a.record(row)
        a.block(DEFAULT, "engine exited")
        b = History(two, state, mode="gpt")
        self.assertEqual(b.nearest([0] * 6, 120), [row | {"agent_mode": "gpt"}])
        self.assertEqual(b.blocked, [DEFAULT])
        self.assertEqual((two / "history.jsonl").read_text(), "")

    def test_history_defaults_to_run_local_and_shared_state_separates_modes(self):
        shared = self.root / "shared"
        for name in ("mock", "gpt", "isolated"):
            (self.root / name).mkdir()
        fake = History(self.root / "mock", shared, mode="mock")
        row = {"W_6d": [0] * 6, "slo_profile": 120}
        fake.record(row)
        fake.block(DEFAULT, "fault")
        live = History(self.root / "gpt", shared, mode="gpt")
        self.assertEqual((live.rows, live.blocked), ([], []))
        live.record(row)
        live.block(DEFAULT, "fault")
        local = History(self.root / "isolated", mode="gpt")
        self.assertEqual((local.rows, local.blocked), ([], []))
        self.assertEqual(local.path, local.shared_history)
        self.assertEqual(local.blacklist, local.shared_blacklist)
        self.assertEqual(
            len(History(self.root / "isolated", shared, mode="gpt").rows), 1
        )

    def test_effects_deadbands(self):
        old = dict(j2=100, cache_hit_rate=0.0, waiting=0.0, retract=0)
        for new, direction in [
            (dict(j2=105, cache_hit_rate=0.009, waiting=0.19, retract=0), "flat"),
            (dict(j2=106, cache_hit_rate=0.011, waiting=0.21, retract=1), "up"),
        ]:
            _, matches, verified = effects(old, new, dict.fromkeys(old, direction))
            self.assertTrue(verified)
            self.assertTrue(all(matches.values()))

    def test_banked_gain_becomes_next_baseline_then_repair(self):
        base = view(score(token=1000))
        improved = view(score(token=400), coord=0.03)
        improved["e"].update(itl_p99=151.0, kv_usage=0.45)
        # A switchback can have two scoring wings belonging to the candidate.
        wings = ((255, 360), (495, 600))
        improved["parts"] = wings
        fixed = view(score())
        self.ctl.evaluate = Mock(
            side_effect=[("severity_gain", base, improved), ("repair", improved, fixed)]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        first, second = self.ctl.history.rows
        self.assertEqual(
            [first["verdict"], second["verdict"]], ["severity_gain", "repair"]
        )
        self.assertEqual(first["tried_cfg"], second["old_cfg"])
        self.assertEqual(self.ctl.evaluate.call_args_list[1].args[0], wings)
        self.assertEqual(first["trigger_reason"], "guard:token")
        self.assertNotIn("reason", first)
        self.assertNotIn("hypothesis_verified", first)
        self.assertTrue(first["accepted"])
        self.assertFalse(first["prediction_all_matched"])
        self.assertEqual(first["after_breaches"], ["token"])
        self.assertEqual(second["after_breaches"], [])
        self.assertEqual(
            first["after_metrics"],
            dict(
                itl_p99=151.0,
                j2=1.0,
                ttft_p50=None,
                ttft_p95=None,
                ttft_p99=None,
                ttft_max=None,
                cache_hit_rate=0.4,
                retract=0,
                waiting=0,
                kv_usage=0.45,
                token_breach_pct=4.0,
                ttft_breach_pct=0.0,
                ret_breach_pct=0.0,
            ),
        )
        contexts = [
            json.loads(l)["input"]
            for l in (self.root / "agent.jsonl").read_text().splitlines()
        ]
        self.assertEqual(contexts[1]["current"], first["tried_cfg"])
        self.assertEqual(contexts[1]["E"], improved["e"])
        self.assertEqual(contexts[1]["reflection"][0]["after_breaches"], ["token"])
        self.assertEqual(self.ctl.current, second["tried_cfg"])
        self.assertEqual(self.ctl.hold_until, 0)

    def test_retain_banked_config_after_inconclusive(self):
        improved = view(score(token=400), coord=0.03)
        improved["parts"] = ((255, 360),)
        self.ctl.evaluate = Mock(
            side_effect=[
                ("severity_gain", view(), improved),
                ("inconclusive", improved, None),
            ]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        first, second = self.ctl.history.rows
        self.assertFalse(second["accepted"])
        self.assertFalse(second["after_assessed"])
        self.assertIsNone(second["after_metrics"]["token_breach_pct"])
        self.assertEqual(self.ctl.current, first["tried_cfg"])
        self.assertEqual(self.ctl.last_safe, first["tried_cfg"])
        self.assertEqual(self.ctl.anchor, improved["phi"])
        self.assertGreater(self.ctl.hold_until, self.t)
        self.assertEqual(
            json.loads((self.root / "events.jsonl").read_text().splitlines()[-1])[
                "event"
            ],
            "commit",
        )

    def test_tier0_rolls_back_to_banked_config(self):
        improved = view(score(token=400))
        improved["parts"] = ((255, 360),)
        self.ctl.evaluate = Mock(
            side_effect=[
                ("severity_gain", view(), improved),
                EngineError("allocation failed"),
            ]
        )
        self.io.server.alive.return_value = True
        self.ctl.episode(((135, 240),), "guard:token")
        banked, failed = self.ctl.history.rows
        self.assertEqual(failed["verdict"], "tier0")
        self.assertEqual(self.ctl.history.blocked, [failed["tried_cfg"]])
        self.assertEqual(self.ctl.current, banked["tried_cfg"])
        self.assertGreater(self.ctl.hold_until, self.t)

    def test_three_attempt_budget_keeps_banked_winner(self):
        improved = view(score(token=400))
        improved["parts"] = ((255, 360),)
        self.ctl.evaluate = Mock(
            side_effect=[
                ("severity_gain", view(), improved),
                ("still_breached", improved, improved),
                ("still_breached", improved, improved),
            ]
        )
        self.ctl.episode(((135, 240),), "guard:token")
        trials = self.ctl.history.rows
        self.assertEqual([r["accepted"] for r in trials], [True, False, False])
        self.assertEqual(self.ctl.current, trials[0]["tried_cfg"])
        self.assertGreater(self.ctl.hold_until, self.t)

    def test_hold_allows_abrupt_j2_deterioration(self):
        self.t = 0
        self.io.seconds = 500
        self.ctl.hold_until = 900
        self.ctl.hold_baseline = view(score(token=500))
        self.ctl.episode = Mock()
        self.ctl.view = Mock(
            side_effect=lambda parts, *_: view(
                score(token=500, j=2 if parts[-1][1] >= 240 else 1)
            )
        )
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((135, 240),), "guard:token")
        )

    def test_hold_requires_consecutive_drift_windows(self):
        self.t = 0
        self.io.seconds = 960
        self.ctl.hold_until = 900
        self.ctl.hold_baseline = view(score(token=500))
        self.ctl.episode = Mock()

        # Guard breach throughout. An isolated excursion and a missing window
        # must not prime the detector for a later excursion.
        def read(parts, label, *args):
            end = parts[-1][1]
            if label == "guard" and end == 360:
                return None
            return view(
                score(token=500), coord=0.8 if end in (240, 480, 720, 840) else 0
            )

        self.ctl.view = Mock(side_effect=read)
        self.io.seconds = 1000
        self.ctl.run()
        self.assertEqual(
            self.ctl.episode.call_args_list[0].args, (((735, 840),), "guard:token")
        )

    def test_steady_fault_restarts_sampling_without_using_old_windows(self):
        tried = DEFAULT | {"chunked_prefill_size": 512}
        self.ctl.current = tried
        self.io.server.alive.return_value = False
        self.ctl.steady = Mock(side_effect=[EngineError("process exited"), None])
        self.ctl.run()
        self.io.server.restart.assert_called_once_with(DEFAULT)
        self.assertEqual(self.ctl.steady.call_args_list[-1].args, (240.0,))
        self.assertEqual(self.ctl.history.blocked, [tried])

    def test_effective_max_running_down_binds_below_observed_running(self):
        from online_tuner.agent import enrich_context

        actions = dict(DEFAULT)
        actions = {
            "schedule_policy": ["fcfs", "spf", "hrrn", "lpm", "lof"],
            "chunked_prefill_size": [512, 1024, 2048, 4096, 8192],
            "max_prefill_tokens": [1024, 2048, 4096, 8192, 16384],
            "enable_mixed_chunk": [True, False],
            "max_running_requests": [16, 32, 64, 128, 256],
            "radix_eviction_policy": ["lru", "lfu"],
        }
        startup = {
            "chunked_prefill_size": 8192,
            "max_prefill_tokens": 16384,
            "max_running_requests": 256,
        }
        cur = DEFAULT | {
            "chunked_prefill_size": 8192,
            "max_prefill_tokens": 16384,
            "max_running_requests": 256,
        }
        ctx = enrich_context(
            {
                "E": {"running": 61.0, "retract": 4.0, "itl_p99": 35.0, "tpot_ms": 6.0},
                "W_6d": [1.4, 5.8, 0.2, 0.1, 0.0, 7.2],
                "slo_ms": 100.0,
                "current": cur,
                "actions": actions,
                "startup": startup,
            }
        )
        # Highest rung strictly below observed E.running=61.0 is 32 (not 128 or 64)
        self.assertEqual(ctx["derived_ratios"]["effective_max_running_down"], 32)
        self.assertEqual(
            ctx["derived_ratios"]["rung_neighbors"]["max_running_requests"]["down"], 128
        )

    def test_traffic_accepts_batched_sse_token_jumps(self):
        import io as pyio
        from online_tuner.traffic import Traffic

        class FakeServer:
            ready = Mock(wait=Mock(return_value=True), is_set=Mock(return_value=True))
            generation = 1

            def http(self, path, body, timeout=15):
                lines = [
                    b'data: {"meta_info":{"id":"r1","completion_tokens":2}}\n',
                    b'data: {"meta_info":{"id":"r1","completion_tokens":4,"prompt_tokens":3,"finish_reason":{"type":"length"}}}\n',
                    b"data: [DONE]\n",
                ]
                return pyio.BytesIO(b"".join(lines))

        with tempfile.TemporaryDirectory() as td:
            tr = Traffic(FakeServer(), Path(td), slo=100, seconds=60)
            req = tr.obs.arrive("r1", 0.0, [1, 2, 3])
            tr.send({"rid": "r1", "input_ids": [1, 2, 3], "max_new_tokens": 4, "output_length": 4}, req)
            self.assertEqual(tr.success, 1)
            self.assertEqual(tr.failed, 0)
            self.assertEqual(len(req.times), 4)

    def test_retract_relief_grants_severity_gain_only_when_tpot_also_improves(self):
        old_s = score(ttft=9000, j=23.4)
        new_s = score(ttft=9000, j=23.3)
        # Retracts slashed 28 -> 0 AND TPOT improved 18.3 -> 11.4ms (-38%) without J2 regression
        self.assertEqual(
            decide(
                old_s,
                new_s,
                old_retract=28,
                new_retract=0,
                old_tpot=18.3,
                new_tpot=11.4,
            ),
            "severity_gain",
        )
        # Same retract drop but TPOT did NOT improve >= 10% -> still_breached
        self.assertEqual(
            decide(
                old_s,
                new_s,
                old_retract=28,
                new_retract=0,
                old_tpot=18.3,
                new_tpot=18.0,
            ),
            "still_breached",
        )


if __name__ == "__main__":
    unittest.main()
