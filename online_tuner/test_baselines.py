"""Unit tests for the 4 paper baselines (Online BO, Discounted LinUCB, GPTuner-Online, Naive LLM)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .agent import ACTIONS, DEFAULT
from .baselines import (
    HAS_OPTUNA,
    DiscountedLinUCBAgent,
    GPTunerOnlineAgent,
    NaiveLLMAgent,
    OnlineBOAgent,
    compute_trial_loss,
)
from .controller import Controller
from .deb import Score


def _view(parts, phi, *, j2=1.2, itl_p99=115.0, waiting=5.0, retract=0, token_bad=40, token_n=500):
    counts = {"token": (token_bad, token_n), "ttft": (0, 50), "ret": (retract, 50)}
    score = Score(counts=counts, j=j2)
    e = dict(
        j2=j2,
        itl_p99=itl_p99,
        ttft_p50=0.4,
        ttft_p95=1.2,
        tpot_ms=25.0,
        waiting=waiting,
        waiting_peak=int(waiting * 2 + 1),
        waiting_first=waiting,
        waiting_last=waiting,
        running=16.0,
        kv_usage=0.85,
        kv_peak=0.95,
        kv_evictable_tokens=2000.0,
        cache_hit_rate=0.25,
        cache_capture_gap=0.10,
        eviction_count=10,
        evicted_tokens=1000,
        retract=retract,
        output_tps=200.0,
        mean_output=120.0,
        cv_output=0.3,
        completed_cohort=40,
        arrivals=50,
        counts=counts,
    )
    return dict(parts=parts, phi=phi, e=e, score=score, pending=[], frozen=[])


class _FakeServer:
    def __init__(self):
        self.limits = dict(chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=2048)
        self.switches = []

    def switch(self, cfg):
        self.switches.append(dict(cfg))
        return {"success": True, "new_config": dict(cfg)}

    def alive(self):
        return True


class _FakeIO:
    def __init__(self, server, views):
        self.server = server
        self.seconds = 2000.0
        self._now = 240.0
        self.obs = SimpleNamespace(slo_ms=100, requests={})
        self._views = list(views)

    def now(self):
        return self._now

    def wait(self, target):
        self._now = max(self._now, float(target))

    def view(self, parts, asof=None):
        return self._views.pop(0) if self._views else None


class PaperBaselinesTests(unittest.TestCase):
    def _run_one_episode(self, agent, *, pre_switch_refresh=True, watchdog=True):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            phi = (2.1, 7.5, 0.5, 0.4, 0.5, 0.4)
            v_old = _view(((210.0, 240.0),), phi, j2=2.0, token_bad=50, token_n=500)
            v_watch = _view(((240.0, 255.0),), phi, j2=0.5, itl_p99=55.0, token_bad=0, token_n=500)
            v_new = _view(((245.0, 270.0),), phi, j2=0.4, itl_p99=50.0, token_bad=0, token_n=500)
            # Provide plenty of views for watch + eval + tail checks
            queue = [v_old, v_watch, v_watch, v_new, v_old, v_old, v_new, v_new]
            srv = _FakeServer()
            io = _FakeIO(srv, queue)
            ctl = Controller(
                io,
                agent,
                dict(DEFAULT),
                root,
                trial_seconds=30,
                guard_window=30,
                max_attempts=2,
                watchdog=watchdog,
                pre_switch_refresh=pre_switch_refresh,
            )
            ctl.episode(((210.0, 240.0),), "guard:token")
            return srv, ctl

    def test_online_bo_tpe_proposes_valid_and_observes_loss(self):
        agent = OnlineBOAgent(window_size=12, seed=7)
        self.assertTrue(HAS_OPTUNA)
        srv, ctl = self._run_one_episode(agent)
        self.assertGreaterEqual(len(srv.switches), 1)
        self.assertEqual(len(agent.observations), 1)
        # Feed 4 more synthetic trials so Optuna TPESampler runs past startup trials
        phi = (2.1, 7.5, 0.5, 0.4, 0.5, 0.4)
        for j_val, pol in [(10.0, "fcfs"), (0.3, "lpm"), (8.0, "lof"), (0.4, "hrrn")]:
            cfg = dict(DEFAULT, schedule_policy=pol)
            agent.observe_outcome(
                candidate_cfg=cfg,
                old_cfg=dict(DEFAULT),
                before_view=_view(((0, 30),), phi, j2=5.0),
                after_view=_view(((30, 60),), phi, j2=j_val, token_bad=0),
                verdict="gain" if j_val < 1 else "degraded",
                accepted=j_val < 1,
                trigger="guard:token",
            )
        obs = {
            "actions": ACTIONS,
            "startup": {"chunked_prefill_size": 8192, "max_prefill_tokens": 16384, "max_running_requests": 2048},
            "current": dict(DEFAULT),
            "W_6d": phi,
            "E": _view(((0, 30),), phi)["e"],
            "reflection": [],
        }
        prop = agent.propose_online(obs, lambda: None)
        cand = prop["candidate_config"]
        self.assertNotEqual(cand, DEFAULT)
        self.assertLessEqual(cand["chunked_prefill_size"], cand["max_prefill_tokens"])

    def test_discounted_linucb_updates_and_prefers_high_reward_arm(self):
        agent = DiscountedLinUCBAgent(gamma=0.85, alpha=0.5, seed=11)
        srv, ctl = self._run_one_episode(agent)
        self.assertEqual(agent._n_updates, 1)
        self.assertGreaterEqual(len(srv.switches), 1)
        # Check reward separation in compute_trial_loss
        phi = (2.0, 8.0, 0.5, 0.1, 0.9, 0.7)
        l_good = compute_trial_loss(
            _view(((0, 30),), phi, j2=5.0),
            _view(((30, 60),), phi, j2=0.5, token_bad=0),
            "repair",
            True,
        )
        l_bad = compute_trial_loss(
            _view(((0, 30),), phi, j2=5.0),
            _view(((30, 60),), phi, j2=8.0, token_bad=80),
            "watchdog_reject",
            False,
        )
        self.assertLess(l_good, l_bad)

    def test_gptuner_online_pruning_seeds_then_coarse_then_fine(self):
        with tempfile.TemporaryDirectory() as td:
            k_path = Path(td) / "gptuner_knowledge.json"
            agent = GPTunerOnlineAgent(
                llm_mode="mock",
                coarse_budget=2,
                knowledge_path=k_path,
                seed=13,
            )
            agent.set_hardware_profile({"isolated_tpot_ms": 1.8, "kv_pool_tokens": 65536})
            phi = (2.1, 7.5, 0.5, 0.4, 0.5, 0.4)
            obs = {
                "actions": ACTIONS,
                "startup": {"chunked_prefill_size": 8192, "max_prefill_tokens": 16384, "max_running_requests": 2048},
                "current": dict(DEFAULT),
                "W_6d": phi,
                "E": _view(((0, 30),), phi)["e"],
                "reflection": [],
            }
            stages = []
            for step in range(7):
                prop = agent.propose_online(obs, lambda: None)
                stages.append(prop["bottleneck_diagnosis"])
                agent.observe_outcome(
                    candidate_cfg=prop["candidate_config"],
                    old_cfg=dict(DEFAULT),
                    before_view=_view(((0, 30),), phi, j2=2.0),
                    after_view=_view(((30, 60),), phi, j2=0.5 + 0.1 * step, token_bad=0),
                    verdict="gain",
                    accepted=True,
                    trigger="guard:token",
                )
            self.assertTrue(k_path.exists())
            saved = json.loads(k_path.read_text(encoding="utf-8"))
            self.assertIn("pruned_domains", saved)
            self.assertIn("coarse_domains", saved)
            # Must progress from LLM seeds -> coarse BO -> fine BO
            self.assertIn("gptuner_seed", stages)
            self.assertIn("gptuner_coarse_bo", stages)
            self.assertIn("gptuner_fine_bo", stages)
            self.assertLess(stages.index("gptuner_seed"), stages.index("gptuner_coarse_bo"))
            self.assertLess(stages.index("gptuner_coarse_bo"), stages.index("gptuner_fine_bo"))

    def test_naive_llm_runs_without_probe_watchdog_or_pre_switch_refresh(self):
        agent = NaiveLLMAgent(llm_mode="mock")
        srv, ctl = self._run_one_episode(agent, pre_switch_refresh=False, watchdog=False)
        self.assertFalse(ctl.watchdog)
        self.assertFalse(ctl.pre_switch_refresh)
        self.assertIsNone(ctl.memory_store)
        self.assertGreaterEqual(len(srv.switches), 1)

    def test_no_verify_direct_apply_never_rolls_back_and_still_observes_loss(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            phi = (2.1, 7.5, 0.5, 0.4, 0.5, 0.4)
            v_old = _view(((210.0, 240.0),), phi, j2=2.0, token_bad=50, token_n=500)
            # Severely degraded after-trial view: with verify_rollback=False it MUST stay applied (no rollback)
            v_bad = _view(((245.0, 270.0),), phi, j2=25.0, itl_p99=250.0, token_bad=200, token_n=500)
            srv = _FakeServer()
            io = _FakeIO(srv, [v_old, v_bad, v_bad, v_bad])
            agent = OnlineBOAgent(window_size=12, seed=9)
            ctl = Controller(
                io,
                agent,
                dict(DEFAULT),
                root,
                trial_seconds=30,
                guard_window=30,
                max_attempts=2,
                verify_rollback=False,
            )
            self.assertFalse(ctl.verify_rollback)
            self.assertFalse(ctl.watchdog)
            self.assertFalse(ctl.pre_switch_refresh)
            ctl.episode(((210.0, 240.0),), "guard:token")
            # Exactly 1 switch (DirectApply), NO rollback switch back to DEFAULT
            self.assertEqual(len(srv.switches), 1)
            self.assertNotEqual(ctl.current, DEFAULT)
            self.assertEqual(ctl.current, srv.switches[0])
            # BO still received the observed loss from the degraded window
            self.assertEqual(len(agent.observations), 1)
            self.assertGreater(agent.observations[0][1], 20.0)

    def test_token_alpha_configurable_guard(self):
        from online_tuner import deb as deb_mod
        from online_tuner.deb import Score, set_token_alpha

        orig = deb_mod.ALPHA["token"]
        try:
            sc = Score({"token": (160, 10000), "ttft": (0, 100), "ret": (0, 100)}, j=1.0)
            set_token_alpha(0.01)
            self.assertIn("token", sc.flags())
            set_token_alpha(0.02)
            self.assertNotIn("token", sc.flags())
        finally:
            set_token_alpha(orig)


if __name__ == "__main__":
    unittest.main()
