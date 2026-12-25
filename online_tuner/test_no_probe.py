import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .run_chutes import Agent, Controller, CHUTES_DEFAULT, startup_probe, unprobed_memory
from .memory import MemoryStore


class NoProbeTest(unittest.TestCase):
    def test_unicode_line_separators_inside_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp), "test")
            msg = "a\x85b\u2028c\u2029d"
            stored = [store.append_episode({"rationale": msg}) for _ in range(2)]
            self.assertEqual(store.load_episodes(), stored)

    def test_no_probe_keeps_guards_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = root / "memory"
            agent = Agent("mock")
            io = SimpleNamespace(obs=SimpleNamespace(slo_ms=100))
            ctl = Controller(io, agent, CHUTES_DEFAULT, root, memory_dir=memory,
                             memory_store=unprobed_memory(True, memory))
            with patch.object(ctl, "probe_hardware") as probe:
                self.assertIsNone(startup_probe(ctl, {}, enabled=False, probe_mixed=True))
                probe.assert_not_called()
                self.assertIsNone(ctl.hardware_profile)
                self.assertTrue(ctl.watchdog and ctl.verify_rollback and ctl.pre_switch_refresh)
                self.assertIsNotNone(ctl.dream_agent)
                self.assertIs(agent.memory_store, ctl.memory_store)
                ctx = agent.enrich_context(dict(current=CHUTES_DEFAULT, slo_ms=100,
                                                E=dict(tpot_ms=40, itl_p99=105)))
                self.assertNotIn("hardware_profile", ctx)
                self.assertFalse({"tpot_ratio", "current_chunk_prefill_to_slo",
                                  "chunk_down_saving_pct"} & ctx["derived_ratios"].keys())
                self.assertEqual(ctx["derived_ratios"]["itl_to_slo"], 1.05)
                self.assertIsNone(unprobed_memory(False, memory))
                startup_probe(ctl, {}, enabled=True, probe_mixed=True)
                probe.assert_called_once()
