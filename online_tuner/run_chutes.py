"""Run experiments.online_tuner2 (SYSTEM_V3 + hardware probe + free-form memory & Dream) against a live SGLang server."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import requests

from . import agent as agent_mod
from . import controller as controller_mod
from . import deb as deb_mod
from .agent import Agent, build_action_space_from_server_info
from .baselines import (
    DiscountedLinUCBAgent,
    GPTunerOnlineAgent,
    NaiveLLMAgent,
    OnlineBOAgent,
)
from .controller import Controller
from .memory import MemoryStore, compute_hw_fingerprint
from .multi_knob_rule import MultiKnobRuleController
from .observation import Observation, TRIGGER, q
from .report import render
from .traffic import Horizon, Traffic

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CHUTES_ACTIONS = dict(
    schedule_policy=["fcfs", "spf", "hrrn", "lpm", "lof"],
    chunked_prefill_size=[128, 256, 512, 1024],
    max_prefill_tokens=[512, 1024, 2048, 4096],
    enable_mixed_chunk=[True, False],
    max_running_requests=[2, 4, 6, 8],
    radix_eviction_policy=["lru", "lfu"],
)
CHUTES_DEFAULT = dict(
    schedule_policy="fcfs",
    chunked_prefill_size=512,
    max_prefill_tokens=4096,
    max_running_requests=8,
    enable_mixed_chunk=True,
    radix_eviction_policy="lru",
)


class LiveServer:
    """Adapter wrapping an already-running local SGLang server for online_tuner."""

    def __init__(self, url, root, log_path, limits, lifecycle_target=None):
        self.url = url.rstrip("/")
        self.root = root.resolve()
        self.log_path = Path(log_path)
        self.lifecycle_target = Path(lifecycle_target) if lifecycle_target else (self.root / "lifecycle.tsv")
        self.generation = 1
        self.ready = threading.Event()
        self.on_fault = None
        self._stop_watch = threading.Event()
        self.limits = dict(limits)
        self._observer_registered = False

    def http(self, path, body=None, timeout=15):
        req = urllib.request.Request(
            self.url + path,
            None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return LOCAL.open(req, timeout=timeout)

    def call(self, path, data=None, timeout=15):
        with self.http(path, data, timeout) as res:
            return json.load(res)

    def alive(self):
        try:
            with self.http("/health", timeout=3) as res:
                return res.status == 200
        except OSError:
            return False

    def prepare(self, initial_config):
        info = self.call("/server_info", timeout=10)
        (self.root / "server-1.json").write_text(json.dumps(info, indent=2))
        startup_max = info.get("max_running_requests")
        if startup_max:
            self.limits["max_running_requests"] = min(self.limits["max_running_requests"], startup_max)
        # Warmup before registering lifecycle observer so lifecycle.tsv only contains trace RIDs.
        for size in (128, 512, 1024):
            out = self.call(
                "/generate",
                dict(
                    input_ids=[400] * size,
                    sampling_params=dict(max_new_tokens=8, ignore_eos=True, temperature=0),
                ),
                timeout=60,
            )
            assert out["meta_info"]["completion_tokens"] == 8
        with self.http("/flush_cache", {}) as res:
            if b"false" in res.read().lower():
                raise RuntimeError("cache flush failed")
        # Clear lifecycle file before registering observer; symlink root/lifecycle.tsv if server writes elsewhere.
        lifecycle = self.root / "lifecycle.tsv"
        if lifecycle.is_symlink() or lifecycle.exists():
            lifecycle.unlink()
        self.lifecycle_target.parent.mkdir(parents=True, exist_ok=True)
        self.lifecycle_target.write_text("")
        if self.lifecycle_target.resolve() != lifecycle.resolve():
            lifecycle.symlink_to(self.lifecycle_target)
        # Unregister stale observer if present from a prior aborted run.
        try:
            self.call("/schedule_policy_unregister", dict(policy_name="tuner_observer"), timeout=10)
        except Exception:
            pass
        reg = self.call(
            "/schedule_policy_register",
            dict(
                policy_name="tuner_observer",
                rank_fn_name="rank",
                register_path=str(Path(__file__).resolve().parent / "engine_observer.py"),
            ),
            timeout=15,
        )
        if not reg.get("success"):
            raise RuntimeError(f"Failed to register tuner_observer: {reg}")
        self._observer_registered = True
        response = self.switch(initial_config)
        self.ready.set()
        return info, response

    def switch(self, c):
        data = dict(c)
        policy = data.pop("schedule_policy")
        data["new_schedule_policy"] = "shortest-prefill-first" if policy == "spf" else policy
        result = self.call("/schedule_policy_switch", data, timeout=20)
        if not result.get("success") or result.get("new_config") != data:
            raise RuntimeError(result)
        return result

    def watch(self, on_fault):
        self.on_fault = on_fault
        self._stop_watch.clear()

        def monitor():
            offset = self.log_path.stat().st_size if self.log_path.exists() else 0
            read_failed = False
            while not self._stop_watch.is_set():
                try:
                    with self.log_path.open("rb") as f:
                        f.seek(offset)
                        for line in f:
                            if not line.endswith(b"\n"):
                                break
                            offset += len(line)
                            if any(
                                s in line
                                for s in (
                                    b"Scheduler hit an exception",
                                    b"Out of memory even after retracting",
                                    b"CUDA out of memory",
                                    b"Failed to allocate memory for",
                                )
                            ):
                                on_fault(line.decode(errors="replace").strip())
                                return
                    read_failed = False
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    if not read_failed:
                        print(f"[WARN] retrying server log read: {exc}", flush=True)
                        read_failed = True
                self._stop_watch.wait(0.5)

        threading.Thread(target=monitor, daemon=True).start()

    def restart(self, c):
        # Cannot recreate external container here; fail fast if engine crashed.
        raise RuntimeError(f"Live server crashed and cannot auto-restart into {c}")

    def cleanup(self, restore_config=None):
        self._stop_watch.set()
        self.ready.clear()
        if restore_config is not None:
            try:
                self.switch(restore_config)
            except Exception:
                pass
        if self._observer_registered:
            try:
                self.call("/schedule_policy_unregister", dict(policy_name="tuner_observer"), timeout=10)
            except Exception:
                pass
        lifecycle = self.root / "lifecycle.tsv"
        if lifecycle.is_symlink() and self.lifecycle_target.exists():
            lifecycle.unlink()
            shutil.copy2(self.lifecycle_target, lifecycle)


class VerboseController(Controller):
    def log(self, event, **fields):
        super().log(event, **fields)
        brief = {
            k: fields[k]
            for k in (
                "reason",
                "config",
                "decision",
                "attempt",
                "error",
                "isolated_tpot_ms",
                "hw_fingerprint",
                "episode_id",
                "final_status",
            )
            if k in fields
        }
        print(f"[t={self.io.now():6.1f}s] {event}: {json.dumps(brief, ensure_ascii=False)}", flush=True)


class FixedController(VerboseController):
    def run(self):
        self.io.wait(self.io.seconds)


class GpuMonitor:
    """1Hz nvidia-smi sampler to audit hardware parity across paired runs."""

    def __init__(self, duration_s=1200):
        self.duration_s = duration_s
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = None

    def start(self):
        def loop():
            cmd = [
                "nvidia-smi",
                "--query-gpu=clocks.gr,temperature.gpu,power.draw,clocks_event_reasons.active",
                "--format=csv,noheader,nounits",
            ]
            while not self.stop_event.is_set():
                try:
                    out = subprocess.check_output(cmd, text=True, timeout=2).strip().splitlines()
                    if out:
                        parts = [x.strip() for x in out[0].split(",")]
                        self.samples.append({
                            "t": time.monotonic(),
                            "clock_mhz": float(parts[0]),
                            "temp_c": float(parts[1]),
                            "power_w": float(parts[2]),
                            "throttle_mask": parts[3] if len(parts) > 3 else "",
                        })
                except Exception:
                    pass
                self.stop_event.wait(1.0)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop_and_summarize(self, responses):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
        iso_all = []
        iso_stages = {}
        for q_idx in range(max(1, int(self.duration_s // 300))):
            iso = []
            for i, r in enumerate(responses):
                if not (q_idx * 300 <= r["start"] < (q_idx + 1) * 300):
                    continue
                if len(r["tokens"]) < 2:
                    continue
                s, e = r["start"], r["end"]
                if not any(j != i and responses[j]["start"] < e and responses[j]["end"] > s for j in range(len(responses))):
                    tpot = (r["tokens"][-1] - r["tokens"][0]) / (len(r["tokens"]) - 1) * 1000.0
                    iso.append(tpot)
                    iso_all.append(tpot)
            iso_stages[f"{q_idx * 5}-{(q_idx + 1) * 5} min"] = {
                "count": len(iso),
                "median_ms": round(statistics.median(iso), 2) if iso else None,
            }
        clks = [s["clock_mhz"] for s in self.samples]
        tmps = [s["temp_c"] for s in self.samples]
        pwrs = [s["power_w"] for s in self.samples]
        masks = {}
        for s in self.samples:
            m = s["throttle_mask"]
            masks[m] = masks.get(m, 0) + 1
        return {
            "gpu_samples": len(self.samples),
            "gpu_mean_clock_mhz": round(statistics.fmean(clks), 1) if clks else None,
            "gpu_min_clock_mhz": min(clks) if clks else None,
            "gpu_max_temp_c": max(tmps) if tmps else None,
            "gpu_mean_power_w": round(statistics.fmean(pwrs), 2) if pwrs else None,
            "gpu_throttle_masks": masks,
            "isolated_requests": len(iso_all),
            "isolated_tpot_median_ms": round(statistics.median(iso_all), 2) if iso_all else None,
            "isolated_by_stage": iso_stages,
        }


def summarize_chutes_metrics(root, duration_s):
    responses = [json.loads(l) for l in (root / "responses.jsonl").read_text().splitlines() if l.strip()]

    def stats(rows):
        if not rows:
            return {}
        ttfts = [(r["tokens"][0] - r["start"]) * 1000 for r in rows if r["tokens"]]
        e2es = [(r["end"] - r["start"]) * 1000 for r in rows]
        tpots = [
            (r["tokens"][-1] - r["tokens"][0]) / (len(r["tokens"]) - 1) * 1000
            for r in rows
            if len(r["tokens"]) > 1
        ]
        return {
            "count": len(rows),
            "ttft_ms": {"p50": round(q(ttfts, 0.50), 2), "p95": round(q(ttfts, 0.95), 2), "p99": round(q(ttfts, 0.99), 2)},
            "e2e_ms": {"p50": round(q(e2es, 0.50), 2), "p95": round(q(e2es, 0.95), 2), "p99": round(q(e2es, 0.99), 2)},
            "tpot_ms": {"p50": round(q(tpots, 0.50), 2), "p95": round(q(tpots, 0.95), 2), "p99": round(q(tpots, 0.99), 2)} if tpots else {},
        }

    out = {"all": stats(responses)}
    for start in range(0, int(duration_s), 300):
        sub = [r for r in responses if start <= r["start"] < start + 300]
        out[f"{start // 60}-{(start + 300) // 60} min"] = stats(sub)
    return out


def startup_probe(ctl, info, *, enabled, probe_mixed):
    if not enabled or not hasattr(ctl, "probe_hardware"):
        return None
    return ctl.probe_hardware(
        info=info,
        candidate_chunks=agent_mod.ACTIONS["chunked_prefill_size"],
        probe_mixed=probe_mixed,
    )


def unprobed_memory(no_probe, memory_dir):
    # The probe normally mounts memory. Keep Dream and episodic feedback in this arm.
    if no_probe and memory_dir is not None:
        return MemoryStore(memory_dir, compute_hw_fingerprint(None))
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--server-log", type=Path, default=Path("/tmp/sglang-online-tuner.log"))
    p.add_argument("--lifecycle-path", type=Path, default=None)
    p.add_argument(
        "--agent-mode",
        choices=["mock", "gpt", "rule", "fixed", "bo", "bandit", "gptuner", "naive_llm"],
        default="gpt",
    )
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--baseline-seed", type=int, default=42)
    p.add_argument("--bo-window", type=int, default=24)
    p.add_argument("--bandit-gamma", type=float, default=0.85)
    p.add_argument("--bandit-alpha", type=float, default=0.65)
    p.add_argument("--gptuner-knowledge", type=Path, default=None)
    p.add_argument("--gptuner-coarse-budget", type=int, default=6)
    p.add_argument("--no-pre-switch-refresh", action="store_true")
    p.add_argument("--no-probe", action="store_true",
                   help="Skip hardware calibration and probe-derived features only")
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable DEB/Watchdog verification and rollback (direct open-loop apply)",
    )
    p.add_argument("--slo-ms", type=int, default=60)
    p.add_argument(
        "--token-alpha",
        type=float,
        default=0.01,
        help="ITL > slo_ms guard breach threshold (default: 0.01 = 1%%)",
    )
    p.add_argument("--duration", type=int, default=1200)
    p.add_argument("--entry-window", type=int, default=60)
    p.add_argument("--guard-window", type=int, default=30)
    p.add_argument("--trial-seconds", type=int, default=30)
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--switchback", action="store_true", help="Enable single Old-switchback on mild drift (default: off; ABA removed)")
    p.add_argument("--severe-drift-norm", type=float, default=2.0, help="Keep the candidate without scoring its gain when W_6d drift norm reaches this threshold (0 disables)")
    p.add_argument("--no-watchdog", action="store_true", help="Disable Tier-1 intra-trial Watchdog")
    p.add_argument("--strict-gain", action="store_true", help="Require >=10%% J2 gain instead of non-degradation acceptance")
    p.add_argument("--j-degradation-tol", type=float, default=1.10, help="Max allowed J2_new/J2_old ratio in non-degradation mode (default: 1.10)")
    p.add_argument("--warmup-seconds", type=int, default=60)
    p.add_argument("--kv-capacity", type=int, default=8192)
    p.add_argument("--read-timeout", type=int, default=45)
    p.add_argument("--initial-policy", default="fcfs")
    p.add_argument("--initial-chunk", type=int, default=None, help="Override initial chunked_prefill_size (e.g. 2048 for large-chunk stress)")
    p.add_argument("--probe-mixed", action="store_true", help="Also run ~1.5s mixed_chunk=True/False startup probe")
    p.add_argument("--auto-actions", action="store_true", help="Derive action grid, startup limits, and kv_capacity from /server_info")
    p.add_argument("--memory-dir", type=Path, default=None, help="Directory for hardware-partitioned episodic log & MEMORY.md")
    p.add_argument("--memory-readonly", action="store_true", help="Read MEMORY.md/episodes without recording new episodes or dreaming")
    p.add_argument("--dream-every", type=int, default=4, help="Run async Dream consolidation every N new episodes (0 disables)")
    a = p.parse_args()
    deb_mod.set_token_alpha(a.token_alpha)

    actions = dict(CHUTES_ACTIONS)
    limits = dict(chunked_prefill_size=1024, max_prefill_tokens=4096, max_running_requests=8)
    kv_capacity = a.kv_capacity
    initial = dict(CHUTES_DEFAULT, schedule_policy=a.initial_policy)
    if a.auto_actions:
        with LOCAL.open(urllib.request.Request(a.url.rstrip("/") + "/server_info"), timeout=10) as res:
            pre_info = json.load(res)
        actions, limits = build_action_space_from_server_info(pre_info)
        kv_capacity = int(pre_info.get("max_total_tokens") or pre_info.get("max_total_num_tokens") or kv_capacity)
        target_chunk = a.initial_chunk if a.initial_chunk is not None else min(512, limits["chunked_prefill_size"])
        initial = dict(
            schedule_policy=a.initial_policy,
            chunked_prefill_size=min(
                actions["chunked_prefill_size"],
                key=lambda x: abs(x - target_chunk),
            ),
            max_prefill_tokens=limits["max_prefill_tokens"],
            max_running_requests=limits["max_running_requests"],
            enable_mixed_chunk=True,
            radix_eviction_policy="lru",
        )
    elif a.initial_chunk is not None:
        initial["chunked_prefill_size"] = min(
            actions["chunked_prefill_size"],
            key=lambda x: abs(x - a.initial_chunk),
        )

    agent_mod.ACTIONS.clear()
    agent_mod.ACTIONS.update(actions)
    controller_mod.ACTIONS = agent_mod.ACTIONS

    a.root.mkdir(parents=True, exist_ok=True)
    trace_copy = a.root / "traces" / "stream.jsonl"
    trace_copy.parent.mkdir(parents=True, exist_ok=True)
    if a.trace.resolve() != trace_copy.resolve():
        shutil.copy2(a.trace, trace_copy)
    trace_lines = [l for l in a.trace.read_text().splitlines() if l.strip()]
    n = sum(1 for l in trace_lines if json.loads(l)["timestamp"] / 1000.0 < a.duration)
    def _record_llm_call(rec):
        agent_mod.append(a.root / "llm_calls.jsonl", rec)

    if a.agent_mode == "rule":
        agent = None
    elif a.agent_mode == "bo":
        agent = OnlineBOAgent(window_size=a.bo_window, seed=a.baseline_seed, on_call=_record_llm_call)
    elif a.agent_mode == "bandit":
        agent = DiscountedLinUCBAgent(
            gamma=a.bandit_gamma,
            alpha=a.bandit_alpha,
            seed=a.baseline_seed,
            on_call=_record_llm_call,
        )
    elif a.agent_mode == "gptuner":
        k_path = a.gptuner_knowledge or (a.root / "gptuner_knowledge.json")
        agent = GPTunerOnlineAgent(
            llm_mode="gpt",
            model=a.model,
            coarse_budget=a.gptuner_coarse_budget,
            window_size=a.bo_window,
            knowledge_path=k_path,
            read_timeout=a.read_timeout,
            seed=a.baseline_seed,
            on_call=_record_llm_call,
        )
    elif a.agent_mode == "naive_llm":
        agent = NaiveLLMAgent(
            llm_mode="gpt",
            model=a.model,
            read_timeout=a.read_timeout,
            on_call=_record_llm_call,
        )
    else:
        agent = Agent(
            "mock" if a.agent_mode == "fixed" else a.agent_mode,
            a.model,
            read_timeout=a.read_timeout,
            on_call=_record_llm_call,
        )
    if agent is not None and a.agent_mode in {"gpt", "gptuner", "naive_llm"} and not agent.api_key:
        p.error("Set OPENAI_API_KEY")

    server = LiveServer(a.url, a.root, a.server_log, limits, lifecycle_target=a.lifecycle_path)
    io = Traffic(server, a.root, a.slo_ms, a.duration)
    io.obs = Observation(capacity=kv_capacity, slo_ms=a.slo_ms)
    use_naive_ablation = a.agent_mode == "naive_llm"
    use_memory_dir = None if a.agent_mode in {"bo", "bandit", "gptuner", "naive_llm"} else a.memory_dir
    use_watchdog = False if use_naive_ablation else (not a.no_watchdog)
    use_pre_switch_refresh = False if (use_naive_ablation or a.no_pre_switch_refresh) else True
    if a.agent_mode == "rule":
        ctl = MultiKnobRuleController(
            io,
            initial,
            a.root,
            slo_ms=a.slo_ms,
            enable_rollback=not a.no_verify,
        )
    else:
        controller_type = FixedController if a.agent_mode == "fixed" else VerboseController
        ctl = controller_type(
            io,
            agent,
            initial,
            a.root,
            a.entry_window,
            TRIGGER,
            k=5,
            min_requests=2,
            memory_dir=use_memory_dir,
            memory_store=unprobed_memory(a.no_probe, use_memory_dir),
            memory_readonly=a.memory_readonly,
            dream_every=a.dream_every,
            probe_mixed=a.probe_mixed,
            trial_seconds=a.trial_seconds,
            guard_window=a.guard_window,
            max_attempts=a.max_attempts,
            watchdog=use_watchdog,
            switchback=a.switchback,
            severe_drift_norm=a.severe_drift_norm if a.severe_drift_norm > 0 else None,
            non_degradation=not a.strict_gain,
            j_degradation_tol=a.j_degradation_tol,
            pre_switch_refresh=use_pre_switch_refresh,
            verify_rollback=not a.no_verify,
            warmup_seconds=a.warmup_seconds,
        )
    gpu_mon = GpuMonitor(duration_s=a.duration)
    restore_cfg = dict(initial)
    hw_profile = None
    try:
        info, response = server.prepare(initial)
        hw_profile = startup_probe(
            ctl, info, enabled=not (a.no_probe or use_naive_ablation), probe_mixed=a.probe_mixed
        )
        if hasattr(ctl, "safe_configs"):
            ctl.safe_configs.insert(0, {
                "schedule_policy": "fcfs",
                "chunked_prefill_size": limits["chunked_prefill_size"],
                "max_prefill_tokens": limits["max_prefill_tokens"],
                "max_running_requests": server.limits["max_running_requests"],
                "enable_mixed_chunk": True,
                "radix_eviction_policy": "lru",
            })
        gpu_mon.start()
        io.start(a.trace)
        ctl.log("initial", config=initial, response=response)
        mode_desc = (
            a.agent_mode
            if a.agent_mode in {"fixed", "rule"}
            else f"{agent.mode}:{agent.model}"
        )
        print(f"Started online_tuner2 ({n} reqs, {a.duration}s, slo={a.slo_ms}ms, mode={mode_desc})", flush=True)
        try:
            ctl.run()
        except Horizon:
            pass
        except BaseException:
            io.stop.set()
            raise
        finally:
            io.finish()
            if hasattr(ctl, "wait_for_dreams"):
                ctl.wait_for_dreams()

        responses_rows = [json.loads(l) for l in (a.root / "responses.jsonl").read_text().splitlines() if l.strip()]
        hardware = gpu_mon.stop_and_summarize(responses_rows)
        (a.root / "hardware.json").write_text(json.dumps(hardware, indent=2))

        switches = [
            (e.get("ack", e["t"]), e["config"])
            for e in map(json.loads, (a.root / "events.jsonl").read_text().splitlines())
            if e["event"] in {"switch", "restart"}
        ]
        sections = []
        for idx, begin in enumerate(range(0, a.duration, 300)):
            end = min(a.duration, begin + 300)
            tag = f"{begin // 60}-{end // 60}m"
            points = [begin, *(t for t, _ in switches if begin < t < end), end]
            for left, right in zip(points, points[1:]):
                v = io.view(((left, right),))
                if not v:
                    continue
                cfg = next((c for t, c in reversed(switches) if t <= left), initial)
                sections.append(dict(regime=tag, begin=left, end=right, config=cfg, **v["e"]))

        chutes_metrics = summarize_chutes_metrics(a.root, a.duration)
        (a.root / "chutes_metrics.json").write_text(json.dumps(chutes_metrics, indent=2))
        telem = [json.loads(l) for l in (a.root / "telemetry.jsonl").read_text().splitlines() if l.strip()]
        hit_d = (telem[-1]["hit"] - telem[0]["hit"]) if len(telem) >= 2 else 0.0
        miss_d = (telem[-1]["miss"] - telem[0]["miss"]) if len(telem) >= 2 else 0.0
        kv_hit_pct = round(100.0 * hit_d / (hit_d + miss_d), 2) if (hit_d + miss_d) > 0 else 0.0
        summary = dict(
            mode=a.agent_mode,
            prompt_version="v3" if a.agent_mode in {"gpt", "mock"} else None,
            hardware_profile=hw_profile,
            memory_enabled=getattr(ctl, "memory_store", None) is not None,
            memory_hw_fingerprint=(
                ctl.memory_store.hw_fingerprint if getattr(ctl, "memory_store", None) is not None else None
            ),
            memory_dream_version=(
                ctl.memory_store.load_state().get("dream_version")
                if getattr(ctl, "memory_store", None) is not None
                else None
            ),
            slo_ms=a.slo_ms,
            model=agent.model if (agent is not None and a.agent_mode in {"gpt", "gptuner", "naive_llm", "bo", "bandit"}) else None,
            planned=n,
            successful=io.success,
            failed=io.failed,
            admitted=len(io.obs.admitted),
            finished=len(io.obs.finished),
            missing_lifecycle=sorted(set(io.obs.requests) - set(io.obs.finished)),
            restarts=server.generation - 1,
            trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest(),
            kv_hit_pct=kv_hit_pct,
            hardware=hardware,
            sections=sections,
            chutes_metrics=chutes_metrics,
        )
        (a.root / "summary.json").write_text(json.dumps(summary, indent=2))
        try:
            render(a.root)
        except Exception as exc:
            print(f"[WARN] report.render failed: {exc}", flush=True)
        print("DONE:", json.dumps({
            "mode": a.agent_mode,
            "successful": io.success,
            "failed": io.failed,
            "switches": len(switches),
            "kv_hit_pct": kv_hit_pct,
            "isolated_tpot_ms": hardware["isolated_tpot_median_ms"],
            "all_metrics": chutes_metrics["all"],
        }, ensure_ascii=False), flush=True)
    finally:
        server.cleanup(restore_config=restore_cfg)


if __name__ == "__main__":
    main()
