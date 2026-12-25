<div align="center">

# GuardTune

### Hardware-Grounded, Verifiable Online LLM Agent Control for Non-Stationary LLM Serving

**Closing the Reliability Gap Between LLM Agents and Live Inference Schedulers**

[English](README.md) | [简体中文](README_zh.md)

[![Engine: SGLang](https://img.shields.io/badge/Engine-SGLang%20Hot--Swap-0072B2.svg)](online_tuner/run_chutes.py)
[![Traces: Mooncake FAST'25](https://img.shields.io/badge/Traces-Mooncake%20FAST'25-009E73.svg)](datasets_real/)
[![Tests: 63/63 Passing](https://img.shields.io/badge/Tests-63%2F63%20Passing-16a34a.svg)](online_tuner/test_v4_guardrails.py)
[![Figures: 12 CCF-A PDF/PNG](https://img.shields.io/badge/Figures-12%20Vector%20PDFs-d97706.svg)](assets/ccfa_figures/)
[![Summary](https://img.shields.io/badge/Paper%20Summary-Markdown-475569.svg)](docs/PAPER_SUMMARY.md)

[Highlights](#key-highlights) • [Motivation](#why-guardtune) • [Architecture](#architecture--mechanisms) • [Results](#empirical-results) • [Quick Start](#quick-start) • [Reproducibility](#reproducing-figures--tests)

</div>

---

**GuardTune** is a closed-loop online scheduler tuner for **SGLang** that turns general-purpose LLMs into safe, hardware-grounded runtime controllers under non-stationary production workloads. Without restarting the inference server or dropping in-flight requests, GuardTune probes hardware latency curves, proposes six-knob hot-swappable scheduler configurations, validates every change statistically, and continuously guards committed configs against delayed burst starvation.

<p align="center">
  <img src="assets/online_control_loop.jpg" alt="GuardTune Online Control Loop" width="960" />
</p>

---

## Key Highlights

- **+44.3 pp Reliability Rescue on the Exact Same LLM (`DeepSeek-V4.1-Flash`):** On real `Mooncake FAST'25` Tool/Agent traffic (`Qwen3-0.6B`, 4,857 requests, same RTX 4090 @ `2681 MHz`), unguarded `Naive LLM` using official `DeepSeek-V4.1-Flash` collapses to **29.50% Joint SLO** ($J_2 = 25.85$). Wrapping the *exact same model* in GuardTune raises Joint SLO to **73.79%** (**#1 of 8**, +2.51 pp over `Fixed HRRN`, McNemar $p = 2.55 \times 10^{-5}$) while cutting tail risk $J_2$ by **−86.0%** ($3.63$). Both GuardTune backbones (`DeepSeek-V4.1-Flash` **73.79%**, `GPT-6.2-Sol` **73.09%**) finish #1 and #2, beating all five dynamic baselines by **+12.9 to +44.3 pp**.
- **7-Way Clean Sweep Across Model Scales (`Qwen3-4B`, Zero Threshold Retuning):** Scaling 6.7× to `Qwen3-4B` (`0.18×`, 1,384 requests) with zero controller retuning, GuardTune's decode-aware hardware prefill budget jumps directly from `chunk=8192 → 512` on Attempt 1 (`t = 1.4 min`), achieving **54.91% Joint SLO (#1)** — **2.37×** `Fixed HRRN` (`23.19%`, $p = 2.8 \times 10^{-65}$) and **+7.66 to +27.02 pp** over every dynamic baseline — while sweeping **#1 in TPOT SLO (91.33%)**, **#1 in TPOT P99 (182.3 ms)**, and **#1 in ITL P99 (114.2 ms)**.
- **Dynamically Surpasses the Hindsight Static Oracle:** Across 3 independent repeats (`14,571` aligned requests), GuardTune (**71.42 ± 1.34%**) significantly outperforms both default `Fixed HRRN-8192` (`69.98 ± 0.46%`, $p = 5.9 \times 10^{-6}$) and the hindsight-optimal static `HRRN-4096` Oracle (`70.64%`, $p = 0.016$) with lower $J_2$ (`3.06` vs. `3.22`) by holding `4096` in steady phases and invoking `Post-Commit Watchdog` burst shedding back to `8192` at `t = 12.6 min`.
- **Strictly Monotonic Ablations & 5-Backbone Safety (incl. `DeepSeek-V4-Pro`):** Removing Pre-Switch Refresh (`−0.84 pp`, $p = 0.0082$), Hardware Probe (`−1.62 pp`, $p = 3.3 \times 10^{-7}$), or Verification (`−4.12 pp`, $p = 9.1 \times 10^{-30}$, $J_2$ **+88%**) degrades performance monotonically. All five heterogeneous LLM backbones — including both official DeepSeek APIs (`DeepSeek-V4.1-Flash` **73.79%**, `DeepSeek-V4-Pro` **72.93%** with lowest ITL P99 `122.5 ms` and tight $J_2 = 3.046$) — stay safe and outperform `Fixed HRRN`.
- **Full-Spectrum Load Sweep & Cross-Config Self-Healing:** Across moderate (`0.45×`), high (`0.65×`), and saturation overload (`0.80×`) pressure tiers on the same RTX 4090, GuardTune gains **+11.51 pp** over `Fixed HRRN` at `0.45×`, finishes **#1 (+4.16 pp over Fixed, +9.2–10.8 pp over Naive/Rule)** at `0.65×`, and degrades gracefully under `0.80×` overload via Watchdog rollback (**+13.9–15.0 pp** and **5.2× lower $J_2$** vs. collapsing Rule/Naive LLM). Starting from an adverse starving config (`LPM + 2048`), GuardTune self-heals to `HRRN` (+5.30 pp, $p = 2.2 \times 10^{-13}$, TTFT P95 **−41%**); under a tight `50 ms` decode SLO, Hardware Probe auto-recalibrates target chunk to `2048` (TPOT P90 **−30%**, ITL P99 **−15%**).
- **Negligible Control-Plane Overhead (>3,900× Faster Than Restart):** **0 failed requests / 0 server restarts** across all formal runs; median hot-switch IPC latency is **7.6–11.5 ms** (vs. **42–66 s** cold SGLang restart = **3,900×–7,400×** faster), and official `DeepSeek-V4.1-Flash` API control costs **~\$0.05 per 20-minute window** (`5.85 s` median latency).

---

## Why GuardTune?

Deploying unguarded LLM agents or black-box optimizers directly inside a live LLM serving loop fails in four recurring ways:

1. **Uncalibrated Knob Moves:** Without probing the target model/GPU's actual prefill and decode latencies, agents either over-cut concurrency/chunks on small models (`Naive LLM` drops to `29.5%` on `0.6B`) or crawl slowly one rung at a time on larger models (`4B`).
2. **Proposal Staleness Under Drift:** While an LLM API thinks for 5–25 s, real request arrival rates and prompt mixtures shift; applying a stale proposal degrades an already changed regime.
3. **Delayed Starvation After Quiet Trials:** Prefix-aware or shortest-first policies (`LPM`/`SPF`) often look great in a quiet 30 s trial window, pass acceptance, and then starve unmatched requests during subsequent burst waves (TTFT P99 exploding past `40–66 s`).
4. **Backbone Variance:** Aggressive LLM backbones over-explore risky moves while conservative backbones stall at zero commits unless wrapped in continuous post-commit safety guards.

---

## Architecture & Mechanisms

GuardTune controls six runtime-swappable SGLang knobs via `/schedule_policy_switch` (with `--auto-actions` automatically deriving legal rungs from `/server_info`):

| Knob | Role | Active Rungs (65K KV, CG-ON) |
| :--- | :--- | :--- |
| `schedule_policy` | Waiting-queue ordering policy | `fcfs`, `spf`, `hrrn`, `lpm`, `lof` |
| `chunked_prefill_size` | Prefill chunk ceiling bounding decode stall per step | `512` – `8192` |
| `max_prefill_tokens` | Per-iteration total prefill token budget | `2048` – `16384` |
| `max_running_requests` | Active decode concurrency cap (KV / retract guard) | `16` – `256` |
| `enable_mixed_chunk` | Mixed prefill-decode batching (single-GPU default: `True`) | `True`, `False` |
| `radix_eviction_policy` | RadixCache eviction strategy | `lru`, `lfu` |

### Five Core Control Mechanisms

1. **Exogenous 6-D State & Rolling Prefix Tree ([observation.py](online_tuner/observation.py)):** Tracks `W_6d = [log(RPS), log(mean_prompt), squash(CV_IAT), squash(CV_prompt), prefix_reuse, squash(hot_kv / kv_cap)]` over a 300 s window to separate workload drift from configuration effects, alongside normalized TTFT ($S_i = \mathrm{TTFT}_i / (1 + L_i/20000)$), tail risk ($J_2 = \sqrt{\frac{1}{N}\sum S_i^2}$), and request-level **Joint SLO** ($S_i \le 2.0\text{ s} \land \mathrm{TPOT}_i \le 100\text{ ms}$).
2. **Decode-Aware Hardware Prefill Step Budget ([agent.py](online_tuner/agent.py)):** Startup probing measures `isolated_tpot_ms` and per-chunk `prefill_ms_by_tokens`, deriving `prefill_step_budget_ms = SLO - min(0.55×SLO, max(0.15×SLO, 4 × isolated_tpot_ms))`. This automatically pins `hardware_target_chunk = 4096` on `0.6B` (protecting against over-cutting) and `512` on `4B` (enabling 1-step direct jumps without manual retuning).
3. **Pre-Switch Drift Refresh ([controller.py](online_tuner/controller.py)):** Re-evaluates the latest telemetry right before hot-switching to abort self-healed episodes or replan stale proposals once.
4. **DEB + Joint SLO Statistical Gate & Drift Starvation Guard ([deb.py](online_tuner/deb.py), [controller.py](online_tuner/controller.py)):** Enforces one-sided 99% Wilson lower-bound guards (`token ≤ 1%`, `ttft ≤ 5%`, `ret ≤ 2%`), blocks Joint SLO regressions (`> 4 pp`), enables symmetric ITL P99 `severity_gain` scoring, and prohibits starvation-prone policy switches (`lpm`/`spf`/`lof`) from sneaking through under regime drift.
5. **Post-Commit Continuous Watchdog, Action Backoff & Episodic Memory ([controller.py](online_tuner/controller.py), [memory.py](online_tuner/memory.py), [dream.py](online_tuner/dream.py)):** Audits committed configs every 15 s and triggers zero-API-wait rollback on two consecutive bad windows (plus 300 s per-action failure cooldown cleared on arrival drift), while hardware-partitioned episodic memory (`max_dist = 1.75, k = 2`) and asynchronous `Dream` consolidation (`MEMORY.md`) support zero-leakage cross-window transfer.

---

## Empirical Results

All formal runs execute on a single **NVIDIA RTX 4090 (24 GB, FP16, 65,536 KV tokens, context 16,384, CUDA Graph Full/Breakable ON, Decode SLO = 100 ms)** with **0 failed requests and 0 server restarts**. All dynamic baselines use native open-loop `--no-verify` unless stated otherwise. Vector PDFs for all 12 standalone figures live in [assets/ccfa_figures/](assets/ccfa_figures/).

### 1. Main Comparison on `Qwen3-0.6B` (Mooncake Tool/Agent 20m, Same Card @ `2681 MHz`)

| Rank | Method | Backbone / Mechanism | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | ITL P99 ↓ | TPOT P99 ↓ | McNemar vs. #1 |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **DeepSeek-V4.1-Flash (Official)** | **`73.79%`** | `78.16%` | `95.20%` | `3.632` | `124.4 ms` | `128.9 ms` | — (`3 commits, 1 PC-RB`) |
| **2** | **GuardTune (Ours)** | **GPT-6.2-Sol** | **`73.09%`** | `77.35%` | `94.44%` | **`3.029`** | `124.0 ms` | `142.6 ms` | `+1.81 pp` vs. HRRN ($p=0.0024$) |
| 3 | Fixed HRRN | Static default (`chunk=8192`) | `71.28%` | `80.50%` | `90.55%` | `2.673` | `164.5 ms` | `221.9 ms` | `−2.51 pp` ($p=2.55\times 10^{-5}$) |
| 4 | Multi-Knob Rule | Heuristic AIMD | `60.20%` | `62.67%` | `97.30%` | `8.956` | `99.8 ms` | `118.8 ms` | `−13.59 pp` ($p=1.98\times 10^{-80}$) |
| 5 | GPTuner-Online | DeepSeek-Flash + BO | `54.23%` | `59.36%` | `94.42%` | `11.320` | `102.7 ms` | `360.5 ms` | `−19.56 pp` ($p=6.33\times 10^{-141}$) |
| 6 | Contextual Bandit | Discounted LinUCB | `54.21%` | `60.24%` | `93.64%` | `7.937` | `138.4 ms` | `242.5 ms` | `−19.58 pp` ($p=5.11\times 10^{-146}$) |
| 7 | Online BO | Sliding Optuna-TPE | `54.05%` | `61.68%` | `91.21%` | `10.979` | `108.9 ms` | `533.6 ms` | `−19.74 pp` ($p=1.43\times 10^{-139}$) |
| 8 | Naive LLM | DeepSeek-Flash (Unguarded) | `29.50%` | `31.60%` | `97.57%` | `25.852` | `78.3 ms` | `163.8 ms` | `−44.29 pp` ($p<10^{-300}$) |

<p align="center">
  <img src="assets/ccfa_figures/fig1_06b_toolagent_main.png" alt="Figure 1: 0.6B Main Comparison" width="880" />
</p>

### 2. Cross-Scale 7-Way Evaluation on `Qwen3-4B` (`0.18×` 20m, 1,384 reqs, Zero Retuning)

| Rank | Method | Joint SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | TTFT P99 ↓ | TPOT P99 ↓ | ITL P99 ↓ | McNemar vs. GuardTune |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **`54.91%` (#1)** | **`91.33%` (#1)** | `5.663` | `18.63 s` | **`182.3 ms` (#1)** | **`114.2 ms` (#1)** | — |
| 2 | Multi-Knob Rule | `47.25%` | `89.31%` | `8.650` | `43.35 s` | `259.5 ms` | `120.0 ms` | `−7.66 pp` ($p=1.36\times 10^{-8}$) |
| 3 | Contextual Bandit | `41.26%` | `76.66%` | `6.358` | `30.68 s` | `1301.4 ms` | `386.7 ms` | `−13.66 pp` ($p=1.46\times 10^{-20}$) |
| 4 | Naive LLM | `40.61%` | `70.45%` | `4.532` | `17.96 s` | `1346.2 ms` | `163.5 ms` | `−14.31 pp` ($p=1.22\times 10^{-19}$) |
| 5 | Online BO | `32.23%` | `62.86%` | `6.103` | `28.31 s` | `1876.4 ms` | `272.9 ms` | `−22.69 pp` ($p=1.41\times 10^{-36}$) |
| 6 | GPTuner-Online | `27.89%` | `66.76%` | `6.663` | `22.79 s` | `2477.2 ms` | `195.2 ms` | `−27.02 pp` ($p=5.59\times 10^{-58}$) |
| 7 | Fixed HRRN (`8192`) | `23.19%` | `58.09%` | `3.871` | `14.81 s` | `970.4 ms` | `775.8 ms` | `−31.72 pp` ($p=2.84\times 10^{-65}$) |

<p align="center">
  <img src="assets/ccfa_figures/fig2_4b_cross_scale_7way.png" alt="Figure 2: Qwen3-4B 7-Way Cross-Scale Comparison" width="880" />
</p>

### 3. Repeatability vs. Static Oracle & Strictly Monotonic Component Ablations (`0.6B`, `2620 MHz`)

<p align="center">
  <img src="assets/ccfa_figures/fig3_06b_repeatability_oracle.png" alt="Figure 3: 3-Run Repeatability and Static Oracle" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig4_module_ablation.png" alt="Figure 4: Component Ablation Study" width="880" />
</p>

### 4. LLM Backbone Sensitivity & Cross-Workload Memory Transfer (`Conv → Tool`)

- **Five Heterogeneous Backbones (`Fig. 5` + `backbone_deepseek_pro_audit.json`)**: Both official DeepSeek APIs (`DeepSeek-V4.1-Flash` **73.79%** @ `2681.5 MHz`, `DeepSeek-V4-Pro` **72.93%** @ `2729.9 MHz` with best ITL P99 `122.5 ms` and tight $J_2 = 3.046$) and all three gateway models (`GPT-6.1-Terra` **72.18%**, `GPT-6.2-Sol` **71.42 ± 1.34%**, `GPT-6.1-Sol` **70.02%**) maintain bounded tail risk ($J_2 \in [3.05, 3.63]$) and 122.5–136 ms ITL P99. Comparing the two official DeepSeek models reveals that faster control-plane latency (`5.85 s` Flash vs. `10.48 s` Pro) slightly benefits Joint SLO while Pro yields tighter tail bounds.
- **Zero-Leakage Cold vs. Warm Transfer (`Fig. 6`, `Conv → Tool`, 3,366 reqs)**: Trained on a non-overlapping 15-minute Conversation window (`mooncake_conv_train_15m`), both Cold (**73.83%**, +2.38 pp, $p=0.0011$) and Warm (**72.99%**, +1.54 pp, $p=0.039$) significantly beat `Fixed HRRN` (`71.45%`), while Warm Start cuts online switches by **−24%** (`17 → 13`), lowers TTFT P95 by **1.5 s**, and drives ITL P99 strictly below the 100 ms SLO (**92.2 ms**, **98.6% TPOT SLO**).

<p align="center">
  <img src="assets/ccfa_figures/fig5_backbone_sensitivity.png" alt="Figure 5: LLM Backbone Sensitivity" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig6_conv_to_tool_cold_warm.png" alt="Figure 6: Conv-to-Tool Drift and Cold vs Warm Transfer" width="880" />
</p>

### 5. Mechanism Case Studies (Live Timelines)

<p align="center">
  <img src="assets/ccfa_figures/fig7_case_study_06b_timeline.png" alt="Figure 7: 0.6B Dynamic Adaptation Timeline" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig8_case_study_4b_timeline.png" alt="Figure 8: Qwen3-4B Hardware Grounding and Starvation Guard Timeline" width="880" />
</p>

### 6. Prefill–Decode Goodput Pareto Frontier & Split Quantile Separation

Decomposing Prefill (TTFT) and Decode (TPOT/ITL) quantiles (`p50/p90/p95/p99`) reveals why single-sided baselines fail: `Fixed HRRN` sacrifices Decode tail (`TPOT P99 222 ms` on 0.6B, `970 ms` on 4B), whereas unguarded dynamic baselines (`Rule`, `BO`, `Bandit`, `GPTuner`, `Naive LLM`) sacrifice Prefill tail (`TTFT P99 35.6–60.3 s`). GuardTune strictly dominates all six baselines on `Qwen3-4B` (**2.37× Goodput**, lowest ITL P99) and anchors the `Qwen3-0.6B` Pareto knee (**#1 Goodput `2.99 req/s`**).

<p align="center">
  <img src="assets/ccfa_figures/fig9_pd_goodput_pareto.png" alt="Figure 9: Goodput-ITL Pareto Frontier (0.6B and 4B)" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig10_pd_quantile_profile.png" alt="Figure 10: Split Prefill TTFT and Decode TPOT Quantile Profiles" width="880" />
</p>

### 7. Concurrency / Load Pressure Sweep (`0.45× / 0.65× / 0.80×`) & Cross-Configuration Robustness

Across 16 same-card runs (`2715–2730 MHz`, 0 failures / 0 restarts, 45,552 requests):
- **Load Pressure Sweep (`Fig. 11`)**: GuardTune gains **+11.51 pp** over `Fixed HRRN` at moderate load (`0.45×`, lowest $J_2 = 0.781$), wins **#1 at high load** (`0.65×`: `80.10%`, **+4.16 pp** vs. Fixed, **+9.2–10.8 pp** vs. Naive/Rule), and degrades gracefully under saturation overload (`0.80×`: Watchdog reverts to max-throughput `HRRN-8192`, holding `35.23%` vs. `21.3%` Rule / `20.3%` Naive LLM with **5.2× lower $J_2$** than Naive LLM's `98 s` TTFT P95 meltdown).
- **Cross-Configuration (`Fig. 12`)**: Starting from an adverse starving configuration (`LPM + 2048`), GuardTune self-heals to `HRRN` (**+5.30 pp**, $p = 2.2 \times 10^{-13}$, TTFT P95 **−41%**); under a tight `50 ms` decode SLO, Hardware Probe automatically recalibrates target chunk from `4096 → 2048` (TPOT P90 **−30%**, ITL P99 **−15%**, Wilcoxon $p = 1.7 \times 10^{-8}$).

<p align="center">
  <img src="assets/ccfa_figures/fig11_load_concurrency_sweep.png" alt="Figure 11: Concurrency and Load Pressure Sweep" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig12_cross_config_adaptation.png" alt="Figure 12: Cross-Configuration Adaptation" width="880" />
</p>

<details>
<summary><b>More Details: Control-Plane Agility vs. Cold Restart, Full Audit Files, and Additional Results</b></summary>

#### Control-Plane Agility & API Cost (0 Restarts, 0 Dropped KV, 0 Failed Requests)

| Setting | Hot Switches | Switch IPC (p50 / p95 / max) | Cold SGLang Restart | Speedup vs. Restart | API P50 / Est. Cost (20m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.6B` GuardTune (`DeepSeek-V4.1-Flash` Official) | `16` | **9.16 ms** / 55.1 ms / 71.7 ms | `42–56 s` | **4,585×–6,114×** | **5.85 s** / **\$0.052** |
| `0.6B` GuardTune (`DeepSeek-V4-Pro` Official) | `15` | **10.72 ms** / 46.4 ms / 58.6 ms | `42–56 s` | **3,918×–5,224×** | `10.48 s` / `126.8K tok` |
| `0.6B` GuardTune (`Conv→Tool` Warm) | `13` | **7.59 ms** / 25.9 ms / 42.9 ms | `42–56 s` | **5,534×–7,378×** | **3.76 s** / `114.2K tok` |
| `4B` GuardTune (`0.18×`) | `13` | **11.52 ms** / 64.9 ms / 68.7 ms | `66 s` | **5,729×** | `17.84 s` / \$0.045–\$0.080 |

#### Additional Artifacts Included in This Repository
- **Unified Audit JSONs:** [acl_unified_06b_audit.json](results/acl_final/acl_unified_06b_audit.json), [v4_complete_t1_t4_audit.json](results/acl_final/v4_complete_t1_t4_audit.json), [acl_zero_gpu_analysis.json](results/acl_final/acl_zero_gpu_analysis.json), [pd_agility_audit.json](results/acl_final/pd_agility_audit.json), [item2_sweep_xconfig_audit.json](results/acl_final/item2_sweep_xconfig_audit.json), [backbone_deepseek_pro_audit.json](results/acl_final/backbone_deepseek_pro_audit.json)
- **Full Development & Paper Summary:** [docs/PAPER_SUMMARY.md](docs/PAPER_SUMMARY.md)
- **ITL Guard Sensitivity (`1%` vs. `2%`):** [results/mooncake_itl2pct_audit.json](results/mooncake_itl2pct_audit.json)
- **Multi-Stage Synthetic Drift Benchmarks:** [assets/synthetic_fixed_vs_cold.png](assets/synthetic_fixed_vs_cold.png) & [assets/synthetic_cold_vs_warm_mem_opt.png](assets/synthetic_cold_vs_warm_mem_opt.png)

</details>

---

## Quick Start

### 1. Install & Run the Full 63-Test Verification Suite

```bash
git clone https://github.com/lxinchenl/sglang-online-tuner.git
cd sglang-online-tuner
pip install -r requirements.txt
python -m unittest discover -s online_tuner -t . -p "test_*.py"
```

### 2. Configure Your LLM Backend

Supports official **DeepSeek API** or any OpenAI-compatible endpoint (via environment variables or `~/.config/sglang-online-tuner/openai.ini` — never commit keys):

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
```

### 3. Prepare Mooncake FAST'25 Traces

Download `conversation_trace.jsonl` and `toolagent_trace.jsonl` from [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake/tree/a91955fbae25cdc41fbb768bd75700a100e917cf/FAST25-release/traces) and generate the calibrated 20-minute streams using `datasets_real/prepare_mooncake.py` (exact window slices and SHA-256 checksums are recorded in `datasets_real/*/manifest.json`).

### 4. Run Against a Live SGLang Server

```bash
# GuardTune (Full: Hardware Probe + Pre-Switch + DEB/Joint SLO Gate + Post-Commit Watchdog)
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_guardtune \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gpt --model deepseek-flash --probe-mixed \
  --memory-dir results/memory_cold

# Ablations & Open-Loop Baselines (--no-verify / --no-probe / --no-pre-switch-refresh)
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_gptuner \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gptuner --model deepseek-flash --no-verify
```

See [online_tuner/BASELINES_README.md](online_tuner/BASELINES_README.md) for `bo`, `bandit`, `gptuner`, `naive_llm`, and `rule` configurations.

---

## Reproducing Figures & Tests

- **Repository Layout:** `online_tuner/` (core controller, hardware probe, DEB/Watchdog, memory/Dream, 5 baselines, 63 unit tests) · `assets/ccfa_figures/` (12 publication-grade standalone PDFs + 300 DPI PNGs) · `results/acl_final/` (all unified audit JSONs & paired significance tests) · `datasets_real/` (Mooncake trace preparation & manifests) · `docs/PAPER_SUMMARY.md`.
- **Regenerate All 12 Publication Figures:** See [generate_ccfa_figures.py](assets/ccfa_figures/generate_ccfa_figures.py), [generate_item1_pd_agility.py](assets/ccfa_figures/generate_item1_pd_agility.py), and [generate_item2_sweep_xconfig.py](assets/ccfa_figures/generate_item2_sweep_xconfig.py).

## Acknowledgments

Built on top of [SGLang](https://github.com/sgl-project/sglang) and evaluated on production traces from [Mooncake (FAST'25)](https://github.com/kvcache-ai/Mooncake), with baseline designs adapted from [GPTuner (VLDB'24)](https://github.com/SolidLao/GPTuner) and [auto-tuning-vllm](https://github.com/InseeFrLab/auto-tuning-vllm).
