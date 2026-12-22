"""Paper baseline tuners sharing the exact Controller/Agent interface.

Implements 4 canonical baselines for top-tier systems evaluation on the identical
SGLang 6-knob action space and online closed-loop controller:
  1. OnlineBOAgent         (--agent-mode bo)       : Sliding-window Optuna-TPE online BO.
  2. DiscountedLinUCBAgent (--agent-mode bandit)   : Non-stationary Discounted LinUCB
                                                     with joint (context, action) features.
  3. GPTunerOnlineAgent    (--agent-mode gptuner)  : GPTuner (VLDB'24) adaptation — 1-shot
                                                     LLM knowledge pruning + warm seeds +
                                                     Coarse-to-Fine Optuna-TPE BO.
  4. NaiveLLMAgent         (--agent-mode naive_llm): Bare zero-shot LLM without startup
                                                     probe, domain heuristics, Watchdog,
                                                     pre-switch refresh, or memory/Dream.
"""

from __future__ import annotations

import configparser
import itertools
import json
import math
import os
import random
import re
import time
from collections import deque
from pathlib import Path

import numpy as np

from .agent import ACTIONS, DEFAULT

KNOBS = tuple(DEFAULT.keys())

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:
    optuna = None
    HAS_OPTUNA = False


# ---------------------------------------------------------------------------
# Shared domain / reward / legality helpers
# ---------------------------------------------------------------------------

def _allowed_domain(actions, startup):
    """Intersect global ACTIONS with startup hardware limits."""
    startup = startup or {}
    dom = {}
    for k in KNOBS:
        vals = list(actions.get(k, ACTIONS[k]))
        if k in startup and startup[k] is not None and vals and isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            capped = [v for v in vals if v <= startup[k]]
            vals = capped or [min(vals)]
        dom[k] = vals
    return dom


def _cfg_key(cfg):
    return tuple(cfg[k] for k in KNOBS)


def is_legal_config(cfg, domain, current=None, blocked=None, tried=None):
    if not isinstance(cfg, dict) or set(cfg) != set(KNOBS):
        return False
    for k in KNOBS:
        if cfg[k] not in domain[k]:
            return False
    if cfg["chunked_prefill_size"] > cfg["max_prefill_tokens"]:
        return False
    if current is not None and cfg == current:
        return False
    if blocked and cfg in blocked:
        return False
    if tried and cfg in tried:
        return False
    return True


def enumerate_legal_configs(domain, current=None, blocked=None, tried=None):
    """Enumerate all legal 6-knob configs under domain (fast: typically 100-600)."""
    blocked_set = {_cfg_key(c) for c in (blocked or []) if isinstance(c, dict) and set(c) == set(KNOBS)}
    tried_set = {_cfg_key(c) for c in (tried or []) if isinstance(c, dict) and set(c) == set(KNOBS)}
    cur_key = _cfg_key(current) if (current and set(current) == set(KNOBS)) else None
    out = []
    lists = [domain[k] for k in KNOBS]
    idx_chunk = KNOBS.index("chunked_prefill_size")
    idx_prefill = KNOBS.index("max_prefill_tokens")
    for comb in itertools.product(*lists):
        if comb[idx_chunk] > comb[idx_prefill]:
            continue
        if cur_key is not None and comb == cur_key:
            continue
        if comb in blocked_set or comb in tried_set:
            continue
        out.append(dict(zip(KNOBS, comb)))
    return out


def compute_trial_loss(before_view, after_view, verdict, accepted):
    """Convert an online trial outcome into a bounded scalar minimization loss."""
    j_before = float((before_view or {}).get("e", {}).get("j2") or 1.0)
    if after_view is None:
        return min(500.0, max(50.0, j_before * 4.0 + 40.0))
    j_after = float(after_view.get("e", {}).get("j2") or 0.0)
    if not math.isfinite(j_after):
        j_after = j_before * 2.0
    score = after_view.get("score")
    flags = score.flags() if (score is not None and hasattr(score, "flags")) else set()
    loss = j_after + 5.0 * len(flags)
    if verdict in ("watchdog_reject", "tier0"):
        loss += 25.0
    elif verdict == "new_breach":
        loss += 10.0
    elif verdict == "degraded":
        loss += 3.0
    return float(max(0.0, min(500.0, loss)))


def _extract_tried(obs):
    return [
        r["tried_cfg"]
        for r in (obs.get("reflection") or [])
        if isinstance(r, dict) and r.get("tried_cfg")
    ]


def _make_proposal(cfg, diagnosis, rationale):
    return {
        "bottleneck_diagnosis": diagnosis,
        "rationale": rationale,
        "candidate_config": dict(cfg),
        "predicted_effects": {"j2": "down"},
    }


def _tpe_suggest(domain, history_pairs, rng, *, current=None, blocked=None, tried=None, seed=42):
    """Suggest one legal config via Optuna-TPE (with pure-numpy fallback)."""
    legal = enumerate_legal_configs(domain, current=current, blocked=blocked, tried=tried)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]

    # Use genuine Optuna TPESampler when installed and >= 2 observations exist
    if HAS_OPTUNA and len(history_pairs) >= 2:
        try:
            sampler = optuna.samplers.TPESampler(
                seed=int(rng.randint(0, 10**6)),
                multivariate=True,
                n_startup_trials=min(4, len(history_pairs)),
            )
            study = optuna.create_study(direction="minimize", sampler=sampler)
            dists = {k: optuna.distributions.CategoricalDistribution(domain[k]) for k in KNOBS}
            for h_cfg, h_loss in history_pairs:
                if all(h_cfg.get(k) in domain[k] for k in KNOBS):
                    tr = optuna.trial.create_trial(
                        params={k: h_cfg[k] for k in KNOBS},
                        distributions=dists,
                        value=float(h_loss),
                    )
                    study.add_trial(tr)
            for _ in range(48):
                t = study.ask(dists)
                cand = {k: t.params[k] for k in KNOBS}
                if is_legal_config(cand, domain, current=current, blocked=blocked, tried=tried):
                    return cand
        except Exception:
            pass

    # Fallback: discrete Parzen-like top-quartile frequency sampler (or uniform warmup)
    if len(history_pairs) >= 4:
        sorted_h = sorted(history_pairs, key=lambda x: x[1])
        k_good = max(1, len(sorted_h) // 3)
        good = [c for c, _ in sorted_h[:k_good]]
        bad = [c for c, _ in sorted_h[k_good:]]
        best_score = -1e9
        best_cand = None
        for cand in rng.sample(legal, min(len(legal), 64)):
            g_sim = sum(sum(1 for k in KNOBS if cand[k] == g.get(k)) for g in good) / (len(good) * len(KNOBS))
            b_sim = sum(sum(1 for k in KNOBS if cand[k] == b.get(k)) for b in bad) / max(1, len(bad) * len(KNOBS))
            sc = (g_sim + 0.1) / (b_sim + 0.1) + rng.uniform(0.0, 0.05)
            if sc > best_score:
                best_score = sc
                best_cand = cand
        if best_cand is not None:
            return best_cand

    return rng.choice(legal)


# ---------------------------------------------------------------------------
# 1. OnlineBOAgent (Sliding-Window Optuna-TPE)
# ---------------------------------------------------------------------------

class OnlineBOAgent:
    """Black-box Online Bayesian Optimization baseline using sliding-window Optuna-TPE."""

    allow_unconstrained_capacity_cut = True

    def __init__(self, *, window_size=24, seed=42, on_call=None):
        self.mode = "bo"
        self.model = "optuna-tpe" if HAS_OPTUNA else "numpy-tpe"
        self.api_key = ""
        self.window_size = int(window_size)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.on_call = on_call
        self.observations: deque[tuple[dict, float]] = deque(maxlen=self.window_size)
        self._blocked: list[dict] = []

    def observe_outcome(self, *, candidate_cfg, old_cfg, before_view, after_view, verdict, accepted, trigger):
        loss = compute_trial_loss(before_view, after_view, verdict, accepted)
        self.observations.append((dict(candidate_cfg), loss))
        if verdict == "tier0" and candidate_cfg not in self._blocked:
            self._blocked.append(dict(candidate_cfg))

    def propose_online(self, obs, check_engine):
        check_engine()
        domain = _allowed_domain(obs.get("actions") or ACTIONS, obs.get("startup"))
        current = obs.get("current") or dict(DEFAULT)
        tried = _extract_tried(obs)
        cand = _tpe_suggest(
            domain,
            list(self.observations),
            self.rng,
            current=current,
            blocked=self._blocked,
            tried=tried,
            seed=self.seed,
        )
        if cand is None:
            legal = enumerate_legal_configs(domain, current=current, blocked=self._blocked)
            cand = self.rng.choice(legal) if legal else dict(current)
        return _make_proposal(
            cand,
            "online_bo_tpe",
            f"Online Optuna-TPE proposal from {len(self.observations)} sliding-window trials.",
        )


# ---------------------------------------------------------------------------
# 2. DiscountedLinUCBAgent (Non-Stationary Contextual Bandit)
# ---------------------------------------------------------------------------

class DiscountedLinUCBAgent:
    """Non-stationary Discounted LinUCB over joint (workload_context, config) features.

    Follows Russac et al. (NeurIPS'19, Weighted Linear Bandits for Non-Stationary
    Environments) with exponential forgetting factor `gamma` and regularized linear UCB
    evaluated across the entire legal discrete action space.
    """

    allow_unconstrained_capacity_cut = True

    _POLICIES = ("fcfs", "spf", "hrrn", "lpm", "lof")

    def __init__(self, *, gamma=0.85, alpha=0.65, reg_lambda=1.0, seed=42, on_call=None):
        self.mode = "bandit"
        self.model = f"d-linucb(g={gamma})"
        self.api_key = ""
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.reg_lambda = float(reg_lambda)
        self.rng = random.Random(int(seed))
        self.on_call = on_call

        # Feature dim: 1 (bias) + 10 (action main effects) + 25 (5 context x 5 key action) = 36
        self.dim = 36
        self.V = self.reg_lambda * np.eye(self.dim, dtype=np.float64)
        self.V_sq = self.reg_lambda * np.eye(self.dim, dtype=np.float64)
        self.b = np.zeros(self.dim, dtype=np.float64)
        self._last_ctx = None
        self._blocked: list[dict] = []
        self._n_updates = 0

    @staticmethod
    def _context_summary(obs_or_view):
        """Extract 5 bounded context indicators in ~[-1, 2] from W_6d + E."""
        if "W_6d" in obs_or_view:
            phi = obs_or_view["W_6d"]
            e = obs_or_view.get("E") or {}
        else:
            phi = obs_or_view.get("phi") or (0.0,) * 6
            e = obs_or_view.get("e") or {}
        rps_n = max(-1.0, min(2.0, (float(phi[0]) - 1.5) / 1.5))
        in_n = max(-1.0, min(2.0, (float(phi[1]) - 7.0) / 1.5))
        reuse = max(0.0, min(1.0, float(phi[4])))
        kv_u = max(0.0, min(1.0, float(e.get("kv_usage") or 0.0)))
        ret_f = 1.0 if (e.get("retract") or 0) > 0 else 0.0
        return np.array([rps_n, in_n, reuse, kv_u, ret_f], dtype=np.float64)

    @classmethod
    def _action_features(cls, cfg, domain):
        pol = [1.0 if cfg["schedule_policy"] == p else 0.0 for p in cls._POLICIES]
        def _norm_log(val, dom_vals):
            lo = math.log2(max(1, min(dom_vals)))
            hi = math.log2(max(1, max(dom_vals)))
            if hi <= lo:
                return 0.0
            return (math.log2(max(1, val)) - lo) / (hi - lo)

        c_n = _norm_log(cfg["chunked_prefill_size"], domain["chunked_prefill_size"])
        p_n = _norm_log(cfg["max_prefill_tokens"], domain["max_prefill_tokens"])
        r_n = _norm_log(cfg["max_running_requests"], domain["max_running_requests"])
        mix = 1.0 if cfg["enable_mixed_chunk"] else 0.0
        lfu = 1.0 if cfg["radix_eviction_policy"] == "lfu" else 0.0
        a_main = np.array(pol + [c_n, p_n, r_n, mix, lfu], dtype=np.float64)  # 10
        a_key = np.array([pol[3], pol[2], c_n, r_n, lfu], dtype=np.float64)    # 5: lpm, hrrn, chunk, run, lfu
        return a_main, a_key

    @classmethod
    def _phi(cls, x5, cfg, domain):
        a_main, a_key = cls._action_features(cfg, domain)
        inter = np.outer(x5, a_key).ravel()  # 25
        return np.concatenate(([1.0], a_main, inter))  # 36

    def observe_outcome(self, *, candidate_cfg, old_cfg, before_view, after_view, verdict, accepted, trigger):
        loss = compute_trial_loss(before_view, after_view, verdict, accepted)
        # Bounded reward in (0, 1] for calibrated UCB confidence radius
        reward = 1.0 / (1.0 + loss / 15.0)
        x5 = self._last_ctx if self._last_ctx is not None else self._context_summary(before_view or {})
        domain = _allowed_domain(ACTIONS, None)
        phi = self._phi(x5, candidate_cfg, domain)

        # Exponentially discounted ridge update
        g = self.gamma
        self.V = g * self.V + (1.0 - g) * self.reg_lambda * np.eye(self.dim) + np.outer(phi, phi)
        self.V_sq = (g * g) * self.V_sq + (1.0 - g * g) * self.reg_lambda * np.eye(self.dim) + np.outer(phi, phi)
        self.b = g * self.b + reward * phi
        self._n_updates += 1
        if verdict == "tier0" and candidate_cfg not in self._blocked:
            self._blocked.append(dict(candidate_cfg))

    def propose_online(self, obs, check_engine):
        check_engine()
        domain = _allowed_domain(obs.get("actions") or ACTIONS, obs.get("startup"))
        current = obs.get("current") or dict(DEFAULT)
        tried = _extract_tried(obs)
        legal = enumerate_legal_configs(domain, current=current, blocked=self._blocked, tried=tried)
        if not legal:
            legal = enumerate_legal_configs(domain, current=current, blocked=self._blocked)
        if not legal:
            return _make_proposal(current, "d_linucb_fallback", "No alternative legal config.")

        x5 = self._context_summary(obs)
        self._last_ctx = x5

        V_inv = np.linalg.inv(self.V)
        theta = V_inv @ self.b
        # Sandwich covariance for Discounted LinUCB: V^{-1} V_sq V^{-1}
        cov = V_inv @ self.V_sq @ V_inv

        Phi = np.vstack([self._phi(x5, cfg, domain) for cfg in legal])
        means = Phi @ theta
        vars_ = np.einsum("ij,jk,ik->i", Phi, cov, Phi)
        ucb = means + self.alpha * np.sqrt(np.maximum(0.0, vars_))
        # Tiny deterministic tie-break jitter for first-step exploration
        ucb = ucb + np.array([self.rng.uniform(0.0, 1e-6) for _ in range(len(legal))])
        best_idx = int(np.argmax(ucb))
        cand = legal[best_idx]
        return _make_proposal(
            cand,
            "discounted_linucb",
            f"D-LinUCB (updates={self._n_updates}, ucb={ucb[best_idx]:.3f}, mean={means[best_idx]:.3f}).",
        )


# ---------------------------------------------------------------------------
# 3. GPTunerOnlineAgent (VLDB'24 GPTuner: LLM Pruning + Coarse-to-Fine BO)
# ---------------------------------------------------------------------------

GPTUNER_PRUNE_SYSTEM = """You are implementing Stage 1 of GPTuner (VLDB'24): Knowledge-Based Knob Pruning and Coarse-to-Fine Space Construction for an SGLang LLM inference server.

Given the available knob domains, startup hardware limits, and hardware probe measurements (if any):
1. Prune clearly harmful or redundant values from each knob domain (`pruned_domains`).
2. Construct a smaller `coarse_domains` subset (2-3 representative rungs per numeric knob, key policies) for Coarse-stage Bayesian Optimization.
3. Recommend exactly 3 diverse, high-potential warm-start seed configurations (`seed_configs`) that cover different serving regimes (e.g., high-prefix-reuse, high-KV-pressure/retract, long-prompt ITL).

Every value MUST belong to the provided `actions` domain and satisfy `chunked_prefill_size <= max_prefill_tokens`.
Return STRICT JSON only:
{
  "pruned_domains": {
    "schedule_policy": [...],
    "chunked_prefill_size": [...],
    "max_prefill_tokens": [...],
    "max_running_requests": [...],
    "enable_mixed_chunk": [...],
    "radix_eviction_policy": [...]
  },
  "coarse_domains": { ... same 6 keys ... },
  "seed_configs": [ { ... 6 knobs ... }, { ... }, { ... } ],
  "rationale": "concise summary of pruning rules"
}"""


def _load_openai_creds(mode):
    cfg = configparser.ConfigParser(interpolation=None)
    if mode != "mock":
        cfg.read(Path.home() / ".config/sglang-online-tuner/openai.ini", encoding="utf-8")
    api_key = os.getenv("OPENAI_API_KEY") or cfg.get("openai", "OPENAI_API_KEY", fallback="")
    base_url = (
        os.getenv("OPENAI_BASE_URL")
        or cfg.get("openai", "OPENAI_BASE_URL", fallback="")
        or "https://api.openai.com/v1"
    )
    return api_key, base_url


def _call_chat_json(base_url, api_key, model, system_prompt, user_payload, *, read_timeout=45, on_call=None):
    import requests

    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    }
    if "api.deepseek.com" in base_url:
        body["thinking"] = {"type": "disabled"}
        body["temperature"] = 0
    t0 = time.monotonic()
    last_exc = None
    for retry in range(3):
        try:
            r = requests.post(
                url,
                json=body,
                headers={"Authorization": "Bearer " + api_key},
                timeout=(15, read_timeout),
                allow_redirects=False,
            )
            lat_ms = (time.monotonic() - t0) * 1000.0
            if r.status_code in (429, 500, 502, 503, 504) and retry < 2:
                time.sleep(2 * (retry + 1))
                continue
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            if callable(on_call):
                on_call(
                    {
                        "model": model,
                        "status": r.status_code,
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "latency_ms": lat_ms,
                    }
                )
            text = data["choices"][0]["message"]["content"].strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
            return json.loads(text)
        except Exception as exc:
            last_exc = exc
            if retry < 2:
                time.sleep(2 * (retry + 1))
                continue
            raise
    raise last_exc


class GPTunerOnlineAgent:
    """GPTuner (VLDB'24) online adaptation: 1-shot LLM knob pruning + Coarse-to-Fine BO.

    Mirrors `references/GPTuner/src/space_optimizer/{coarse_space,fine_space}.py`:
      - Offline/startup knowledge pruning via a single LLM call (or cached JSON artifact).
      - Online Stage 1: evaluate LLM-suggested warm-start seed configurations.
      - Online Stage 2 (Coarse BO): Optuna-TPE over the pruned `coarse_domains`.
      - Online Stage 3 (Fine BO): Optuna-TPE warm-started with coarse observations over
        the pruned `pruned_domains` (full fine space within LLM-pruned bounds).
    """

    allow_unconstrained_capacity_cut = True

    def __init__(
        self,
        *,
        llm_mode="gpt",
        model="gpt-6.2-sol",
        coarse_budget=6,
        window_size=24,
        knowledge_path=None,
        read_timeout=45,
        seed=42,
        on_call=None,
    ):
        self.mode = "gptuner"
        self.llm_mode = llm_mode
        self.model = model
        self.api_key, self.base_url = _load_openai_creds(llm_mode)
        self.coarse_budget = int(coarse_budget)
        self.window_size = int(window_size)
        self.knowledge_path = Path(knowledge_path) if knowledge_path else None
        self.read_timeout = int(read_timeout)
        self.rng = random.Random(int(seed))
        self.on_call = on_call

        self._pruned = None
        self._coarse = None
        self._seeds: list[dict] = []
        self._seed_idx = 0
        self._rationale = ""
        self.hardware_profile = None
        self.observations: deque[tuple[dict, float]] = deque(maxlen=self.window_size)
        self._total_evals = 0
        self._blocked: list[dict] = []

    def set_hardware_profile(self, hw_profile):
        self.hardware_profile = dict(hw_profile) if hw_profile else None

    @staticmethod
    def _sanitize_domain(raw_dom, full_domain):
        out = {}
        raw_dom = raw_dom if isinstance(raw_dom, dict) else {}
        for k in KNOBS:
            vals = [v for v in (raw_dom.get(k) or []) if v in full_domain[k]]
            out[k] = vals if vals else list(full_domain[k])
        return out

    @staticmethod
    def _default_heuristic_pruning(full_domain):
        """Deterministic offline knowledge pruning used in mock mode or on LLM failure."""
        pruned = {k: list(v) for k, v in full_domain.items()}
        if True in pruned["enable_mixed_chunk"]:
            pruned["enable_mixed_chunk"] = [True]
        # Coarse space: up to 3 evenly spaced rungs per numeric knob
        coarse = {}
        for k, vals in pruned.items():
            if len(vals) > 3 and isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
                coarse[k] = sorted({vals[0], vals[len(vals) // 2], vals[-1]})
            else:
                coarse[k] = list(vals)
        max_p = max(pruned["max_prefill_tokens"])
        max_r = max(pruned["max_running_requests"])
        min_r = min(pruned["max_running_requests"])
        mid_c = coarse["chunked_prefill_size"][len(coarse["chunked_prefill_size"]) // 2]
        low_c = coarse["chunked_prefill_size"][0]
        high_c = coarse["chunked_prefill_size"][-1]
        seeds = [
            {
                "schedule_policy": "lpm" if "lpm" in pruned["schedule_policy"] else pruned["schedule_policy"][0],
                "chunked_prefill_size": min(mid_c, max_p),
                "max_prefill_tokens": max_p,
                "max_running_requests": max_r,
                "enable_mixed_chunk": pruned["enable_mixed_chunk"][0],
                "radix_eviction_policy": "lfu" if "lfu" in pruned["radix_eviction_policy"] else pruned["radix_eviction_policy"][0],
            },
            {
                "schedule_policy": "hrrn" if "hrrn" in pruned["schedule_policy"] else pruned["schedule_policy"][0],
                "chunked_prefill_size": min(high_c, max_p),
                "max_prefill_tokens": max_p,
                "max_running_requests": min_r,
                "enable_mixed_chunk": pruned["enable_mixed_chunk"][0],
                "radix_eviction_policy": "lru" if "lru" in pruned["radix_eviction_policy"] else pruned["radix_eviction_policy"][0],
            },
            {
                "schedule_policy": "hrrn" if "hrrn" in pruned["schedule_policy"] else pruned["schedule_policy"][0],
                "chunked_prefill_size": min(low_c, max_p),
                "max_prefill_tokens": max_p,
                "max_running_requests": max_r,
                "enable_mixed_chunk": pruned["enable_mixed_chunk"][0],
                "radix_eviction_policy": "lru" if "lru" in pruned["radix_eviction_policy"] else pruned["radix_eviction_policy"][0],
            },
        ]
        return {
            "pruned_domains": pruned,
            "coarse_domains": coarse,
            "seed_configs": seeds,
            "rationale": "Fallback/mock GPTuner pruning (mixed_chunk=True, 3-rung coarse grid).",
        }

    def _ensure_pruned_space(self, full_domain, obs):
        if self._pruned is not None:
            return
        parsed = None
        if self.knowledge_path and self.knowledge_path.exists():
            try:
                parsed = json.loads(self.knowledge_path.read_text(encoding="utf-8"))
            except Exception:
                parsed = None
        if parsed is None:
            if self.llm_mode == "gpt" and self.api_key:
                payload = {
                    "actions": full_domain,
                    "startup": obs.get("startup"),
                    "hardware_profile": self.hardware_profile or obs.get("hardware_profile"),
                    "slo_ms": obs.get("slo_ms"),
                }
                try:
                    parsed = _call_chat_json(
                        self.base_url,
                        self.api_key,
                        self.model,
                        GPTUNER_PRUNE_SYSTEM,
                        payload,
                        read_timeout=self.read_timeout,
                        on_call=self.on_call,
                    )
                except Exception as exc:
                    print(f"[GPTUNER] 1-shot pruning LLM failed ({exc}), using fallback pruning", flush=True)
                    parsed = self._default_heuristic_pruning(full_domain)
            else:
                parsed = self._default_heuristic_pruning(full_domain)
            if self.knowledge_path:
                self.knowledge_path.parent.mkdir(parents=True, exist_ok=True)
                self.knowledge_path.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")

        self._pruned = self._sanitize_domain(parsed.get("pruned_domains"), full_domain)
        self._coarse = self._sanitize_domain(parsed.get("coarse_domains"), self._pruned)
        self._seeds = [
            c for c in (parsed.get("seed_configs") or [])
            if is_legal_config(c, self._pruned)
        ]
        self._rationale = str(parsed.get("rationale") or "")

    def observe_outcome(self, *, candidate_cfg, old_cfg, before_view, after_view, verdict, accepted, trigger):
        loss = compute_trial_loss(before_view, after_view, verdict, accepted)
        self.observations.append((dict(candidate_cfg), loss))
        self._total_evals += 1
        if verdict == "tier0" and candidate_cfg not in self._blocked:
            self._blocked.append(dict(candidate_cfg))

    def propose_online(self, obs, check_engine):
        check_engine()
        full_domain = _allowed_domain(obs.get("actions") or ACTIONS, obs.get("startup"))
        self._ensure_pruned_space(full_domain, obs)
        current = obs.get("current") or dict(DEFAULT)
        tried = _extract_tried(obs)

        # Stage 1: LLM-recommended warm-start seeds
        while self._seed_idx < len(self._seeds):
            cand = self._seeds[self._seed_idx]
            self._seed_idx += 1
            if is_legal_config(cand, self._pruned, current=current, blocked=self._blocked, tried=tried):
                return _make_proposal(
                    cand,
                    "gptuner_seed",
                    f"GPTuner Stage-1 LLM seed #{self._seed_idx}. {self._rationale[:120]}",
                )

        # Stage 2 vs Stage 3: Coarse BO -> Fine BO
        in_coarse = self._total_evals < (len(self._seeds) + self.coarse_budget)
        active_dom = self._coarse if in_coarse else self._pruned
        stage_tag = "gptuner_coarse_bo" if in_coarse else "gptuner_fine_bo"
        cand = _tpe_suggest(
            active_dom,
            list(self.observations),
            self.rng,
            current=current,
            blocked=self._blocked,
            tried=tried,
        )
        if cand is None:
            cand = _tpe_suggest(
                full_domain,
                list(self.observations),
                self.rng,
                current=current,
                blocked=self._blocked,
                tried=tried,
            )
        if cand is None:
            legal = enumerate_legal_configs(full_domain, current=current, blocked=self._blocked)
            cand = self.rng.choice(legal) if legal else dict(current)
        return _make_proposal(
            cand,
            stage_tag,
            f"GPTuner {stage_tag} (evals={self._total_evals}, window={len(self.observations)}).",
        )


# ---------------------------------------------------------------------------
# 4. NaiveLLMAgent (Zero-Shot Bare LLM Ablation Baseline)
# ---------------------------------------------------------------------------

NAIVE_LLM_SYSTEM = """You are an online configuration tuner for an SGLang LLM serving engine.
Given the current runtime metrics (`E`), trigger reason, current configuration (`current`), and allowed knob values (`actions` within `startup` limits), propose a better configuration JSON.

Rules:
- Every knob value must be in `actions` and <= `startup` limits.
- `chunked_prefill_size` must be <= `max_prefill_tokens`.
- `candidate_config` must differ from `current` and from previously tried configs in `reflection`.
- Return STRICT JSON only:
{
  "bottleneck_diagnosis": "brief diagnosis",
  "rationale": "brief rationale",
  "candidate_config": {
    "schedule_policy": "...",
    "chunked_prefill_size": ...,
    "max_prefill_tokens": ...,
    "max_running_requests": ...,
    "enable_mixed_chunk": true/false,
    "radix_eviction_policy": "..."
  },
  "predicted_effects": {"j2": "down"}
}"""


class NaiveLLMAgent:
    """Zero-shot bare LLM baseline (no hardware probe, no domain rules, no memory)."""

    allow_unconstrained_capacity_cut = True

    def __init__(self, *, llm_mode="gpt", model="gpt-6.2-sol", read_timeout=45, on_call=None):
        self.mode = "naive_llm"
        self.llm_mode = llm_mode
        self.model = model
        self.api_key, self.base_url = _load_openai_creds(llm_mode)
        self.read_timeout = int(read_timeout)
        self.on_call = on_call

    def propose_online(self, obs, check_engine):
        check_engine()
        # Deliberately strip hardware_profile, derived_ratios, memory_bundle, anchor_shift
        bare_obs = {
            "trigger": obs.get("trigger"),
            "slo_ms": obs.get("slo_ms"),
            "current": obs.get("current"),
            "actions": obs.get("actions"),
            "startup": obs.get("startup"),
            "E": obs.get("E"),
            "reflection": obs.get("reflection") or [],
            "rejection_feedback": obs.get("rejection_feedback") or [],
        }
        if self.llm_mode != "gpt" or not self.api_key:
            domain = _allowed_domain(obs.get("actions") or ACTIONS, obs.get("startup"))
            current = obs.get("current") or dict(DEFAULT)
            tried = _extract_tried(obs)
            legal = enumerate_legal_configs(domain, current=current, tried=tried)
            cand = legal[0] if legal else dict(current)
            return _make_proposal(cand, "naive_llm_mock", "Mock zero-shot LLM proposal.")

        data = _call_chat_json(
            self.base_url,
            self.api_key,
            self.model,
            NAIVE_LLM_SYSTEM,
            bare_obs,
            read_timeout=self.read_timeout,
            on_call=self.on_call,
        )
        check_engine()
        return data
