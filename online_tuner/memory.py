"""Fact-first online memory store for online_tuner2 (Claude Code Auto-Memory style).

Captures full multi-attempt episode trajectories (including trials, Switchback/ABA
verification, Watchdog rollbacks, Tier-0 faults, and banked severity gains) with
symmetric before/after workload, performance, hardware speed, and config facts.

Layout under <memory_dir>/<hw_fingerprint>/:
- episodes.jsonl            (Append-only raw factual episode trajectories)
- MEMORY.md                 (Free-form concise Markdown notes written by DreamAgent)
- state.json                (Metadata: dream_version, consolidated_count)
- snapshots/MEMORY_vNNN.md  (Immutable history of prior MEMORY.md versions)
"""

import json
import math
import os
import re
import time
from pathlib import Path

from .observation import TRIGGER, q, shift

MAX_MEMORY_LINES = 80
MAX_MEMORY_CHARS = 3200
DEFAULT_RETRIEVE_K = 2
DEFAULT_MAX_RETRIEVE_DIST = 1.75


def compute_hw_fingerprint(hw_profile):
    """Build a stable filesystem-safe hardware+model partition key."""
    if not hw_profile:
        return "default_hw"
    model = str(hw_profile.get("model") or "unknown").split("/")[-1]
    model = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip("-").lower()
    dtype = str(hw_profile.get("dtype") or "auto").lower()
    tp = int(hw_profile.get("tp_size") or 1)
    kv = int(hw_profile.get("kv_pool_tokens") or 0)
    cg = 1 if hw_profile.get("cuda_graph_decode_enabled") else 0
    return f"{model}_{dtype}_tp{tp}_kv{kv}_cg{cg}"


def diff_config(old_cfg, new_cfg):
    """Return {knob: [old, new]} for changed knobs only."""
    if not old_cfg or not new_cfg:
        return {}
    return {
        k: [old_cfg.get(k), new_cfg.get(k)]
        for k in sorted(set(old_cfg) | set(new_cfg))
        if old_cfg.get(k) != new_cfg.get(k)
    }


def _unsquash(x):
    if x is None or x >= 0.999:
        return None
    return round(x / (1.0 - x), 2)


def decode_workload(phi):
    """Convert 6D W_6d vector into human-readable workload features."""
    if not phi or len(phi) < 6:
        return {}
    return {
        "rps": round(math.exp(phi[0]), 2),
        "mean_input_tokens": round(math.exp(phi[1]), 1),
        "iat_cv": _unsquash(phi[2]),
        "input_cv": _unsquash(phi[3]),
        "prefix_reuse": round(phi[4], 3),
        "hot_kv_ratio": _unsquash(phi[5]),
    }


def _extract_hw_itls(obs, parts):
    """Compute decode ITL floor (p25/p50) and max 15s-binned median ITL directly from in-memory obs."""
    reqs = getattr(obs, "requests", None)
    if not isinstance(reqs, dict) or not parts:
        return {"decode_itl_p25_ms": None, "decode_itl_p50_ms": None, "max_15s_itl_p50_ms": None}
    itls = []
    bins_15s = {}
    in_parts = lambda t: any(a <= t < b for a, b in parts)
    for r in list(reqs.values()):
        ts = list(getattr(r, "times", None) or ())
        if len(ts) < 2:
            continue
        for i in range(1, len(ts)):
            if in_parts(ts[i]):
                dt = (ts[i] - ts[i - 1]) * 1000.0
                itls.append(dt)
                bk = int(ts[i] // 15) * 15
                bins_15s.setdefault(bk, []).append(dt)
    bin_meds = [q(vs, 0.50) for vs in bins_15s.values() if len(vs) >= 20]
    return {
        "decode_itl_p25_ms": round(q(itls, 0.25), 2) if itls else None,
        "decode_itl_p50_ms": round(q(itls, 0.50), 2) if itls else None,
        "max_15s_itl_p50_ms": round(max(bin_meds), 2) if bin_meds else None,
    }


def summarize_view_facts(view, obs=None, *, config=None):
    """Build symmetric factual {window_s, config, W_6d, workload, perf, hw} from a controller view."""
    if not view:
        return None
    parts = view.get("parts") or ()
    phi = view.get("phi")
    e = view.get("e") or {}
    score = view.get("score")

    breaches = sorted(score.flags()) if score is not None else []
    counts = e.get("counts") or {}
    tok_k, tok_n = counts.get("token", (0, 0))
    breach_pct = round(100.0 * tok_k / tok_n, 2) if tok_n else None
    hit = e.get("cache_hit_rate")

    def _r(val, digits=2):
        return round(val, digits) if val is not None else None

    return {
        "window_s": [[round(float(a), 1), round(float(b), 1)] for a, b in parts],
        "config": dict(config) if config else None,
        "W_6d": [round(float(x), 4) for x in phi] if phi else None,
        "workload": decode_workload(phi),
        "perf": {
            "arrivals": e.get("arrivals"),
            "j2": _r(e.get("j2"), 3),
            "ttft_p50_ms": _r(e["ttft_p50"] * 1000.0, 1) if e.get("ttft_p50") is not None else None,
            "ttft_p95_ms": _r(e["ttft_p95"] * 1000.0, 1) if e.get("ttft_p95") is not None else None,
            "ttft_p99_ms": _r(e["ttft_p99"] * 1000.0, 1) if e.get("ttft_p99") is not None else None,
            "ttft_max_ms": _r(e["ttft_max"] * 1000.0, 1) if e.get("ttft_max") is not None else None,
            "tpot_ms": _r(e.get("tpot_ms"), 2),
            "itl_p99_ms": _r(e.get("itl_p99"), 2),
            "itl_breach_pct": breach_pct,
            "waiting_avg": _r(e.get("waiting"), 2),
            "waiting_peak": e.get("waiting_peak"),
            "waiting_first": _r(e.get("waiting_first"), 2),
            "waiting_last": _r(e.get("waiting_last"), 2),
            "running": _r(e.get("running"), 2),
            "kv_avg": _r(e.get("kv_usage"), 3),
            "kv_peak": _r(e.get("kv_peak"), 3),
            "kv_hit_pct": _r(hit * 100.0, 2) if hit is not None else None,
            "cache_capture_gap": _r(e.get("cache_capture_gap"), 3),
            "eviction_count": e.get("eviction_count"),
            "retract": e.get("retract") or 0,
            "output_tps": _r(e.get("output_tps"), 1),
            "breaches": breaches,
        },
        "hw": _extract_hw_itls(obs, parts),
    }


def _strip_w6d(block):
    if not isinstance(block, dict):
        return block
    return {k: v for k, v in block.items() if k != "W_6d"}


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


class MemoryStore:
    """Fact-first episodic trajectory log + free-form MEMORY.md partitioned by hw_fingerprint."""

    def __init__(self, base_dir, hw_fingerprint="default_hw"):
        self.base_dir = Path(base_dir)
        self.hw_fingerprint = hw_fingerprint
        self.root = self.base_dir / hw_fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "snapshots").mkdir(parents=True, exist_ok=True)

        self.episodes_path = self.root / "episodes.jsonl"
        self.memory_md_path = self.root / "MEMORY.md"
        self.state_path = self.root / "state.json"

    def load_episodes(self):
        if not self.episodes_path.exists():
            return []
        # Only physical record endings delimit JSONL. U+0085 and U+2028 can
        # occur inside a valid model-generated JSON string.
        with self.episodes_path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def append_episode(self, episode: dict):
        existing = self.load_episodes()
        ep = dict(episode)
        if not ep.get("episode_id"):
            ep["episode_id"] = f"ep_{len(existing) + 1:03d}"
        ep.setdefault("hw_fingerprint", self.hw_fingerprint)
        ep.setdefault("timestamp", round(time.time(), 1))
        _append_jsonl(self.episodes_path, ep)
        return ep

    def load_state(self):
        if not self.state_path.exists():
            return {"hw_fingerprint": self.hw_fingerprint, "dream_version": 0, "consolidated_count": 0}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def load_memory_md(self):
        if not self.memory_md_path.exists():
            return ""
        lines = self.memory_md_path.read_text(encoding="utf-8").splitlines()
        text = "\n".join(lines[:MAX_MEMORY_LINES]).strip()
        if len(text) > MAX_MEMORY_CHARS:
            text = text[: MAX_MEMORY_CHARS - 30].rstrip() + "\n...(truncated)"
        return text

    def save_memory_md(self, md_text: str, *, processed_count: int):
        state = self.load_state()
        new_ver = int(state.get("dream_version", 0)) + 1
        clean_md = md_text.strip() + "\n"

        snap = self.root / "snapshots" / f"MEMORY_v{new_ver:03d}.md"
        _atomic_write_text(snap, clean_md)
        _atomic_write_text(self.memory_md_path, clean_md)

        new_state = {
            "hw_fingerprint": self.hw_fingerprint,
            "dream_version": new_ver,
            "consolidated_count": int(processed_count),
            "timestamp": round(time.time(), 1),
        }
        _atomic_write_text(self.state_path, json.dumps(new_state, indent=2, ensure_ascii=False))
        return new_state, clean_md

    @staticmethod
    def compact_episode(ep):
        attempts = []
        for att in ep.get("attempts") or []:
            item = {
                "attempt": att.get("attempt"),
                "before": _strip_w6d(att.get("before")),
                "action": att.get("action"),
                "after": _strip_w6d(att.get("after")),
                "outcome": att.get("outcome"),
            }
            if att.get("decision_before"):
                item["decision_before"] = _strip_w6d(att.get("decision_before"))
            if att.get("timing"):
                item["timing"] = att.get("timing")
            attempts.append(item)
        return {
            "episode_id": ep.get("episode_id"),
            "trigger": ep.get("trigger"),
            "slo_ms": ep.get("slo_ms"),
            "initial_before": _strip_w6d(ep.get("initial_before")),
            "attempts": attempts,
            "final_status": ep.get("final_status"),
            "final_config": ep.get("final_config"),
        }

    @staticmethod
    def _brief_snapshot(block, *, include_workload=True):
        if not isinstance(block, dict):
            return None
        w = block.get("workload") or {}
        p = block.get("perf") or {}
        snap = {}
        if include_workload:
            snap["rps"] = w.get("rps")
            snap["in_tok"] = w.get("mean_input_tokens")
            snap["reuse"] = w.get("prefix_reuse")
        snap.update(
            {
                "wait": p.get("waiting_avg"),
                "j2": p.get("j2"),
                "ttft95": p.get("ttft_p95_ms"),
                "itl99": p.get("itl_p99_ms"),
                "kv_peak": p.get("kv_peak"),
                "hit": p.get("kv_hit_pct"),
            }
        )
        if p.get("breaches"):
            snap["breaches"] = p["breaches"]
        if p.get("retract"):
            snap["retract"] = p["retract"]
            if p.get("tpot_ms") is not None:
                snap["tpot"] = p["tpot_ms"]
        return {k: v for k, v in snap.items() if v is not None}

    @classmethod
    def brief_episode(cls, ep, *, dist=None):
        """Ultra-compact factual episode summary for online prompt injection (~250-350 chars/attempt)."""
        attempts = []
        for idx, att in enumerate(ep.get("attempts") or []):
            out = att.get("outcome") or {}
            act = att.get("action") or {}
            item = {
                "attempt": att.get("attempt"),
                "changed": act.get("changed"),
                "verdict": out.get("verdict"),
                "accepted": out.get("accepted"),
                "before": cls._brief_snapshot(att.get("before"), include_workload=(idx == 0)),
                "after": cls._brief_snapshot(att.get("after"), include_workload=False),
            }
            if out.get("watchdog_signals"):
                item["watchdog"] = out["watchdog_signals"]
            if out.get("error"):
                item["error"] = out["error"]
            attempts.append(item)
        summary = {
            "episode_id": ep.get("episode_id"),
            "trigger": ep.get("trigger"),
            "final_status": ep.get("final_status"),
            "attempts": attempts,
        }
        if dist is not None:
            summary["dist"] = round(float(dist), 2)
        return summary

    def retrieve_similar(
        self,
        W_6d,
        k=DEFAULT_RETRIEVE_K,
        *,
        max_dist=DEFAULT_MAX_RETRIEVE_DIST,
        brief=True,
    ):
        """Return up to k episode summaries within max_dist of W_6d (sorted closest first)."""
        if k <= 0:
            return []
        eps = self.load_episodes()
        if not eps:
            return []

        def dist(ep):
            phi = (ep.get("initial_before") or {}).get("W_6d")
            if W_6d and phi and len(W_6d) == 6 and len(phi) == 6:
                return math.hypot(*shift(W_6d, phi, TRIGGER))
            return 99.0

        scored = []
        for ep in eps:
            d = dist(ep)
            if max_dist is not None and d > max_dist:
                continue
            scored.append((d, ep))
        scored.sort(key=lambda pair: pair[0])
        selected = scored[:k]
        if brief:
            return [self.brief_episode(ep, dist=d) for d, ep in selected]
        return [self.compact_episode(ep) for _, ep in selected]

    def load_context_bundle(
        self,
        W_6d,
        k=DEFAULT_RETRIEVE_K,
        *,
        max_dist=DEFAULT_MAX_RETRIEVE_DIST,
    ):
        md = self.load_memory_md()
        rel = self.retrieve_similar(W_6d, k=k, max_dist=max_dist, brief=True)
        if not md and not rel:
            return None
        state = self.load_state()
        return {
            "hw_fingerprint": self.hw_fingerprint,
            "dream_version": state.get("dream_version", 0),
            "memory_md": md,
            "relevant_episodes": rel,
        }
