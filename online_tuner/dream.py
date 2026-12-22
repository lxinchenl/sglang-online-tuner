"""Free-form Auto-Dream Memory Consolidator for online_tuner2 (Claude Code style).

Periodically synthesizes concise engineering notes (MEMORY.md, <= 150 lines)
from accumulated online tuning episodes — including multi-attempt trial/rollback
chains, Switchback/ABA evaluations, Tier-1 Watchdog rejections, and Tier-0 faults.
"""

import configparser
import json
import os
import threading
import time
from pathlib import Path

from .memory import MAX_MEMORY_CHARS, MAX_MEMORY_LINES, MemoryStore

DREAM_SYSTEM = f"""You maintain `MEMORY.md` — a concise, practical engineering notebook for an online SGLang tuning agent running on a single hardware/model setup.

You are given:
- `current_memory_md`: your existing MEMORY.md (empty on first Dream).
- `hardware_profile`: startup probe measurements for this machine (if available).
- `episodes`: raw factual trajectories of past tuning episodes. Each episode contains:
  - `trigger` (`guard:*` or `arrival_drift`) and `initial_before` (trigger-time window shown to the agent before LLM thinking: workload, perf, hw, config).
  - `attempts`: ordered list of trial attempts inside that episode, each with:
    - `before` (refreshed pre-switch Old baseline immediately preceding the trial window: workload, perf, hw, config)
    - `decision_before` (optional: window shown to the agent when it differs from `initial_before`) and `timing` (`propose_latency_s`, `old_refreshed`, `pre_switch_drift_norm`, `reproposed_on_stale`)
    - `action` (changed knobs, rationale, predicted_effects)
    - `after` (new config's trial window, or Watchdog fault window, or null on Tier-0 crash)
    - `outcome` (`verdict`: repair/gain/non_degraded/severity_gain/accepted_drift/keep/degraded/new_breach/still_breached/watchdog_reject/tier0/inconclusive, `accepted`, `rolled_back`, `switchback_used`, `watchdog_signals`, `recovered_after_rollback`, `error`, `prediction_all_matched`)
  - `final_status` and `final_config`.

Write the updated `MEMORY.md` directly in clean Markdown (NO JSON wrapper, NO outer code fences). You have full freedom to organize, merge, revise, and prune notes like a senior systems engineer maintaining a crisp runbook.

Guiding principles:
1. **Separate true negative evidence from non-committal rollbacks (CRITICAL)**:
   - **Strong positive evidence**: `repair` / `gain` / `severity_gain` commits with clean workload/hw parity; `non_degraded` means accepted safely without degradation (check actual before/after perf deltas to see whether it improved or was neutral).
   - **Accepted after drift**: `accepted_drift` keeps the candidate online under a changed workload. Treat its before/after changes as unverified and exclude the attempt from positive or negative evidence about the candidate.
   - **Strong negative evidence**: `watchdog_reject` (with `recovered_after_rollback=true`), `new_breach`, `degraded` (J2 regressed beyond tolerance), or `tier0` faults — clearly warn against these knob moves under matching conditions.
   - **Weak / non-conclusive rollbacks**: `keep` only means the candidate was flat or improved by <10% over that specific baseline; `inconclusive` means traffic drifted or the window was too noisy to decide; `still_breached` only means the candidate did NOT fully clear all guard breaches within a single 30s trial window (or could not achieve full relief under an escalating storm). **NEVER turn `keep`, `inconclusive`, or `still_breached` rollbacks into blanket prohibitions** (e.g., do NOT write "Stop proposing X entirely" or "Never reduce max_running_requests"). For `still_breached`, always inspect `before` vs `after` deltas (`retract`, `tpot_ms`, `j2`, `itl_p99_ms`, `waiting_avg`): if the move reduced retracts or latency without clearing the guard, note it as partial relief / insufficient step size rather than a bad direction. Always scope lessons to the exact transition and baseline (e.g., "`hrrn -> lpm` yielded <10% marginal gain" is very different from "`fcfs -> lpm`").
   - Always compare `before.workload` vs `after.workload` AND `before.hw` vs `after.hw` (`decode_itl_p25_ms`, `max_15s_itl_p50_ms`) before attributing an outcome to a config change; note confounders (host throttling or traffic shifts) rather than falsely blaming a policy.
2. **Ground notes in evidence & distinguish confidence**:
   - Cite real `ep_xxx` IDs (or `startup_probe`) inline so every note is auditable.
   - Note what works, under what workload/queue/KV/baseline conditions, what actually degraded performance, and hardware quirks from `startup_probe`.
3. **Keep it ultra-tight and high-signal (strictly <= {MAX_MEMORY_LINES} lines AND <= {MAX_MEMORY_CHARS} chars)**:
   - Organize as crisp per-regime bullet rules (Hardware Constraints / Verified Wins by Regime / Verified Pitfalls) rather than verbose prose or episode-by-episode narratives; merge duplicates and prune outdated notes."""


def should_trigger_dream(store: MemoryStore, *, every_n=4):
    """Trigger Dream whenever at least `every_n` new episodes accumulated since last Dream."""
    if every_n <= 0:
        return False, "disabled"
    eps = store.load_episodes()
    if not eps:
        return False, "no_episodes"
    state = store.load_state()
    new_n = len(eps) - int(state.get("consolidated_count", 0))
    if new_n >= every_n:
        return True, f"periodic_{new_n}_new_episodes"
    return False, f"waiting ({new_n}/{every_n})"


class DreamAgent:
    """Periodic free-form Markdown memory consolidator."""

    def __init__(self, mode="gpt", model=None, *, read_timeout=180):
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
        self._lock = threading.Lock()

    def _mock_dream(self, payload):
        eps = payload["episodes"]
        lines = [
            f"# Online Tuner Memory (`{payload['hw_fingerprint']}`)",
            "",
            f"- Consolidated {len(eps)} episodes.",
        ]
        for ep in eps[-5:]:
            atts = [
                f"a{a.get('attempt')}:{((a.get('action') or {}).get('changed'))}->{(a.get('outcome') or {}).get('verdict')}"
                for a in (ep.get("attempts") or [])
            ]
            lines.append(f"- `{ep['episode_id']}` ({ep.get('trigger')} -> {ep.get('final_status')}): {', '.join(atts)}")
        return "\n".join(lines)

    def _call_llm(self, payload):
        import requests

        url = self.base_url.rstrip("/") + "/chat/completions"
        req_body = dict(
            model=self.model,
            messages=[
                dict(role="system", content=DREAM_SYSTEM),
                dict(role="user", content=json.dumps(payload, ensure_ascii=False)),
            ],
        )
        if "api.deepseek.com" in self.base_url:
            req_body["thinking"] = {"type": "disabled"}
            req_body["temperature"] = 0

        t0 = time.monotonic()
        last_exc = None
        for retry in range(4):
            try:
                response = requests.post(
                    url,
                    json=req_body,
                    headers={"Authorization": "Bearer " + self.api_key},
                    timeout=(15, self.read_timeout),
                    allow_redirects=False,
                )
                if response.status_code in (429, 500, 502, 503, 504) and retry < 3:
                    wait_s = 5 * (2**retry)
                    print(
                        f"[DREAM:{self.model}] HTTP {response.status_code} (retry {retry + 1}/3 in {wait_s}s)",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                response.raise_for_status()
                text = response.json()["choices"][0]["message"]["content"].strip()
                if text.startswith("```"):
                    lines = text.splitlines()
                    text = "\n".join(
                        lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                    ).strip()
                print(f"[DREAM:{self.model}] consolidated in {time.monotonic() - t0:.1f}s", flush=True)
                return text
            except Exception as exc:
                last_exc = exc
                if retry < 3 and isinstance(exc, requests.RequestException):
                    wait_s = 5 * (2**retry)
                    time.sleep(wait_s)
                    continue
                raise
        raise last_exc

    def run_dream(self, store: MemoryStore, *, hardware_profile=None, trigger_reason="periodic"):
        """Synthesize updated free-form MEMORY.md from raw episodes and save atomically."""
        with self._lock:
            eps = store.load_episodes()
            if not eps:
                return None, None
            payload = {
                "trigger_reason": trigger_reason,
                "hw_fingerprint": store.hw_fingerprint,
                "hardware_profile": hardware_profile,
                "current_memory_md": store.load_memory_md(),
                "episodes": [MemoryStore.compact_episode(ep) for ep in eps],
            }
            md_text = self._mock_dream(payload) if self.mode == "mock" else self._call_llm(payload)
            if not md_text or not md_text.strip():
                raise RuntimeError("DreamAgent returned empty MEMORY.md")
            return store.save_memory_md(md_text, processed_count=len(eps))

    def run_dream_async(self, store: MemoryStore, *, hardware_profile=None, trigger_reason="periodic"):
        """Run Dream in a background daemon thread so online monitoring is never blocked."""
        def worker():
            try:
                self.run_dream(store, hardware_profile=hardware_profile, trigger_reason=trigger_reason)
            except Exception as exc:
                print(f"[DREAM:ASYNC_ERR] {exc}", flush=True)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        return th
