<div align="center">

# GuardTune

### 面向非平稳大模型推理的硬件接地、可验证在线调度自调优系统

**弥合 LLM Agent 与真实在线推理调度器之间的可靠性鸿沟**

[English](README.md) | [简体中文](README_zh.md)

[![Engine: SGLang](https://img.shields.io/badge/Engine-SGLang%20Hot--Swap-0072B2.svg)](online_tuner/run_chutes.py)
[![Traces: Mooncake FAST'25](https://img.shields.io/badge/Traces-Mooncake%20FAST'25-009E73.svg)](datasets_real/)
[![Tests: 63/63 Passing](https://img.shields.io/badge/Tests-63%2F63%20Passing-16a34a.svg)](online_tuner/test_v4_guardrails.py)
[![Figures: 12 CCF-A PDF/PNG](https://img.shields.io/badge/Figures-12%20Vector%20PDFs-d97706.svg)](assets/ccfa_figures/)
[![Summary](https://img.shields.io/badge/Paper%20Summary-Markdown-475569.svg)](docs/PAPER_SUMMARY.md)

[核心亮点](#核心亮点) • [问题动机](#为什么需要-guardtune) • [系统架构](#系统架构与核心机制) • [实验结果](#核心实验结果) • [快速开始](#快速开始)

</div>

---

**GuardTune** 是面向 **SGLang** 的闭环在线调度参数自调优系统。在不重启推理服务、不丢弃在途请求的前提下，GuardTune 通过启动硬件延迟探针、六旋钮毫秒级热切换、统计双端验收与提交后持续保护门禁，将通用大模型转化为非平稳生产流量下的可靠在线控制器。

<p align="center">
  <img src="assets/online_control_loop.jpg" alt="GuardTune 在线控制闭环" width="960" />
</p>

---

## 核心亮点

- **同一官方模型 `DeepSeek-V4.1-Flash` 提升 +44.3 个百分点：** 在真实生产轨迹 `Mooncake FAST'25` Tool/Agent（`Qwen3-0.6B`，4,857 条请求，同卡 `2681 MHz`）上，无护栏 `Naive LLM` 崩盘至 **29.50% Joint SLO**（$J_2 = 25.85$）；接入 GuardTune 后，*同一个官方模型* 跃升至 **73.79%**（**8 路第 1**，超越 `Fixed HRRN` **+2.51 pp**，$p = 2.55 \times 10^{-5}$），尾延迟惩罚 $J_2$ 骤降 **−86.0%**（`3.63`）。两套 GuardTune 底座（`DeepSeek-V4.1-Flash` **73.79%**、`GPT-6.2-Sol` **73.09%**）包揽冠亚军，领先其余 5 个动态基线 **+12.9 至 +44.3 pp**。
- **跨 6.7× 模型尺度（`Qwen3-4B`）零重调阈值七路登顶：** 在 `Qwen3-4B`（`0.18×`，1,384 条请求）上不改动任何控制器阈值，GuardTune 的扣除 Decode 开销硬件预填充预算在首轮（`t = 1.4 min`）一步直跳 `chunk=8192 → 512`，拿下 **Joint SLO 54.91%（#1，2.37× Fixed HRRN，$p = 2.8 \times 10^{-65}$）**、**TPOT SLO 91.33%（#1）**、**TPOT P99 182.3 ms（#1）** 与 **ITL P99 114.2 ms（#1）** 全场四项第一。
- **统计显著超越事后静态 Oracle：** 在 0.6B 三次独立重复（`14,571` 条对齐请求）中，GuardTune（**71.42 ± 1.34%**）同时显著超越默认 `Fixed HRRN-8192`（`69.98 ± 0.46%`，$p = 5.9 \times 10^{-6}$）和事后最优静态 `Static Oracle HRRN-4096`（`70.64%`，$p = 0.016$），且 $J_2$ 更低（`3.06` vs `3.22`），直观证明了“稳态控 ITL + 突发秒级泄洪”的动态在线价值。
- **严格单调模块消融 & 五套异构底座稳健收敛：** 逐一移除切换前复检（`−0.84 pp`）、硬件探针（`−1.62 pp`）与验收回滚（`−4.12 pp`，$J_2$ 暴涨 **+88%**）均呈严格单调退化；五套异构 LLM 底座（含官方 `DeepSeek-V4.1-Flash` **73.79%** 与 `DeepSeek-V4-Pro` **72.93%** / 最优 ITL P99 `122.5 ms`）全部稳定收敛、零崩盘。
- **三档并发负载扫描 & 跨配置自救验证：** 在同卡 `0.45×`（中载）/ `0.65×`（高载）/ `0.80×`（饱和过载）三档压力下，GuardTune 中载大胜 HRRN **`+11.51 pp`**（最低 $J_2=0.781$），高载唯一夺冠（**`80.10%`**, 领先 HRRN `+4.16 pp`、领先 Rule/Naive `+9.2–10.8 pp`），过载下经 Watchdog 自动退回极限配置实现优雅退化（领先 Rule/Naive **`+13.9–15.0 pp`**，**$J_2$ 比 Naive 低 5.2×**）。从饥饿起点 `LPM+2048` 启动可一键自救至 `HRRN`（**`+5.30 pp`**，$p=2.2\times 10^{-13}$，TTFT P95 **−41%**）；在严苛 `50 ms` SLO 下自动将目标分块收紧至 `2048`（TPOT P90 **−30%**，ITL P99 **−15%**）。
- **极低控制面开销（比重启快 >3,900×）：** 全部正式实验 **0 失败 / 0 重启**；热切换中位 IPC 延迟仅 **7.6–11.5 ms**（对比冷启动 SGLang `42–66 s` 提速 **3,900×–7,400×**），官方 `DeepSeek-V4.1-Flash` 每 20 分钟仅耗约 **\$0.05**（中位响应 `5.85 s`）。

---

## 为什么需要 GuardTune？

直接把无护栏 LLM Agent 或黑盒优化器接入在线推理引擎，会在真实非平稳流量下遭遇四类典型失效：

1. **缺乏物理接地：** 不清楚当前模型/显卡的单步预填充与解码耗时，在小模型上盲目限并发/过砍分块（`Naive LLM` 在 0.6B 跌至 `29.5%`），在大模型上又只能低效逐级爬坡。
2. **漂移导致提案过期：** LLM API 思考的 5–25 秒内流量分布已发生变化，过时提案上线即恶化当前工况。
3. **静默期验收后的延迟饥饿：** `LPM`/`SPF` 在短暂平稳窗口里看似收益明显，但上线后遭遇突发峰值会饿死未命中长尾请求（TTFT P99 飙升至 `40–66 s`）。
4. **跨底座行为方差：** 激进底座容易盲目探索导致队列崩盘，保守底座则容易反复回滚卡在零提交。

---

## 系统架构与核心机制

GuardTune 通过 SGLang `/schedule_policy_switch` 在迭代间隙毫秒级热切换 6 个调度旋钮（`--auto-actions` 自动从 `/server_info` 派生合法档位）：

| 旋钮 | 作用 | 合法档位（65K KV, CG-ON） |
| :--- | :--- | :--- |
| `schedule_policy` | 等待队列排序策略 | `fcfs`, `spf`, `hrrn`, `lpm`, `lof` |
| `chunked_prefill_size` | Prefill 分块上限（控制单步对 Decode 的抢占时长） | `512` – `8192` |
| `max_prefill_tokens` | 单次迭代总 Prefill Token 预算 | `2048` – `16384` |
| `max_running_requests` | 最大并发运行请求数（防 KV 池过载与 Retract 风暴） | `16` – `256` |
| `enable_mixed_chunk` | 混批 Prefill 与 Decode（单卡默认建议保持 `True`） | `True`, `False` |
| `radix_eviction_policy` | RadixCache 前缀缓存驱逐策略 | `lru`, `lfu` |

核心机制包括：
1. **6 维外生负载状态与 300s 滚动前缀树（[observation.py](online_tuner/observation.py)）**：解耦外部流量漂移与引擎配置效应，同步监测归一化首字延迟 $S_i = \mathrm{TTFT}_i / (1 + L_i/20000)$、综合尾延迟惩罚 $J_2$ 与请求级 **Joint SLO**（$S_i \le 2.0\text{ s}$ 且 $\mathrm{TPOT}_i \le 100\text{ ms}$）。
2. **扣除 Decode 开销的硬件预填充步预算（[agent.py](online_tuner/agent.py)）**：启动探针实测 `isolated_tpot_ms` 与分块延迟，按 `prefill_step_budget_ms = SLO - min(0.55×SLO, max(0.15×SLO, 4 × isolated_tpot_ms))` 计算目标分块（0.6B 自动锁定 `4096` 防过砍，4B 首轮直跳 `512`）。
3. **Pre-Switch 漂移复检（[controller.py](online_tuner/controller.py)）**：API 返回后、热切换前复核最新窗口，拦截过期提案与自愈空操作。
4. **DEB + Joint SLO 联合统计验收与漂移防饥饿（[deb.py](online_tuner/deb.py)、[controller.py](online_tuner/controller.py)）**：结合三项 99% Wilson 护栏（`token ≤ 1%`, `ttft ≤ 5%`, `ret ≤ 2%`）、Joint SLO 回归上限（`4 pp`）及对称 ITL 严重度改善，禁止 `lpm`/`spf`/`lof` 借漂移混过验收。
5. **Post-Commit 持续 Watchdog、失败动作冷却与情景记忆（[controller.py](online_tuner/controller.py)、[memory.py](online_tuner/memory.py)、[dream.py](online_tuner/dream.py)）**：提交后每 15s 持续监测，连续 2 窗恶化零 API 等待毫秒级回滚，对重复失败动作施加 300s 冷却，并通过硬件分区情景记忆（`max_dist=1.75, k=2`）与异步 Dream 反思（`MEMORY.md`）支持零泄漏热启动迁移。

---

## 核心实验结果

全部正式实验在单卡 **RTX 4090（FP16，65,536 KV，16,384 上下文，CUDA Graph ON，Decode SLO = 100 ms）** 上完成，全部 **0 失败 / 0 重启**。12 张独立顶会配图的矢量 PDF 与 300 DPI PNG 均保存在 [assets/ccfa_figures/](assets/ccfa_figures/)。

### 1. 主实验 1：`Qwen3-0.6B` Mooncake Tool/Agent 20m 同卡 8 路对比（4,857 reqs，`2681 MHz`）

| 排名 | 方法 | 底座 / 机制 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | ITL P99 ↓ | TPOT P99 ↓ | vs. #1 (McNemar) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **DeepSeek-V4.1-Flash (官方)** | **`73.79%`** | `78.16%` | `95.20%` | `3.632` | `124.4 ms` | `128.9 ms` | 冠军基准 (`3 commits, 1 PC回滚`) |
| **2** | **GuardTune (Ours)** | **GPT-6.2-Sol** | **`73.09%`** | `77.35%` | `94.44%` | **`3.029`** | `124.0 ms` | `142.6 ms` | vs HRRN `+1.81 pp` ($p=0.0024$) |
| 3 | Fixed HRRN | 静态默认 (`8192`) | `71.28%` | `80.50%` | `90.55%` | `2.673` | `164.5 ms` | `221.9 ms` | `−2.51 pp` ($p=2.55\times 10^{-5}$) |
| 4 | Multi-Knob Rule | 启发式 AIMD | `60.20%` | `62.67%` | `97.30%` | `8.956` | `99.8 ms` | `118.8 ms` | `−13.59 pp` ($p=1.98\times 10^{-80}$) |
| 5 | GPTuner-Online | DeepSeek-Flash + BO | `54.23%` | `59.36%` | `94.42%` | `11.320` | `102.7 ms` | `360.5 ms` | `−19.56 pp` ($p=6.33\times 10^{-141}$) |
| 6 | Contextual Bandit | LinUCB | `54.21%` | `60.24%` | `93.64%` | `7.937` | `138.4 ms` | `242.5 ms` | `−19.58 pp` ($p=5.11\times 10^{-146}$) |
| 7 | Online BO | Optuna TPE | `54.05%` | `61.68%` | `91.21%` | `10.979` | `108.9 ms` | `533.6 ms` | `−19.74 pp` ($p=1.43\times 10^{-139}$) |
| 8 | Naive LLM | DeepSeek-Flash (无护栏) | `29.50%` | `31.60%` | `97.57%` | `25.852` | `78.3 ms` | `163.8 ms` | `−44.29 pp` ($p<10^{-300}$) |

<p align="center">
  <img src="assets/ccfa_figures/fig1_06b_toolagent_main.png" alt="Fig 1: 0.6B 同卡 8 路主实验" width="880" />
</p>

### 2. 主实验 2：`Qwen3-4B` 跨尺度完整 7 路对比（`0.18×` 20m，1,384 reqs，零重调阈值）

| 排名 | 方法 | Joint SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | TTFT P99 ↓ | TPOT P99 ↓ | ITL P99 ↓ | vs. GuardTune (McNemar) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **`54.91%` (#1)** | **`91.33%` (#1)** | `5.663` | `18.63 s` | **`182.3 ms` (#1)** | **`114.2 ms` (#1)** | 冠军基准 |
| 2 | Multi-Knob Rule | `47.25%` | `89.31%` | `8.650` | `43.35 s` | `259.5 ms` | `120.0 ms` | `−7.66 pp` ($p=1.36\times 10^{-8}$) |
| 3 | Contextual Bandit | `41.26%` | `76.66%` | `6.358` | `30.68 s` | `1301.4 ms` | `386.7 ms` | `−13.66 pp` ($p=1.46\times 10^{-20}$) |
| 4 | Naive LLM | `40.61%` | `70.45%` | `4.532` | `17.96 s` | `1346.2 ms` | `163.5 ms` | `−14.31 pp` ($p=1.22\times 10^{-19}$) |
| 5 | Online BO | `32.23%` | `62.86%` | `6.103` | `28.31 s` | `1876.4 ms` | `272.9 ms` | `−22.69 pp` ($p=1.41\times 10^{-36}$) |
| 6 | GPTuner-Online | `27.89%` | `66.76%` | `6.663` | `22.79 s` | `2477.2 ms` | `195.2 ms` | `−27.02 pp` ($p=5.59\times 10^{-58}$) |
| 7 | Fixed HRRN (`8192`) | `23.19%` | `58.09%` | `3.871` | `14.81 s` | `970.4 ms` | `775.8 ms` | `−31.72 pp` ($p=2.84\times 10^{-65}$) |

<p align="center">
  <img src="assets/ccfa_figures/fig2_4b_cross_scale_7way.png" alt="Fig 2: Qwen3-4B 跨尺度 7 路对比" width="880" />
</p>

### 3. 三次重复超越静态 Oracle & 严格单调模块消融（`0.6B`，`2620 MHz`）

<p align="center">
  <img src="assets/ccfa_figures/fig3_06b_repeatability_oracle.png" alt="Fig 3: 三次重复与静态 Oracle" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig4_module_ablation.png" alt="Fig 4: 核心模块消融" width="880" />
</p>

### 4. 四套异构底座敏感性 & 跨业务漂移冷热记忆迁移（`Conv → Tool`）

<p align="center">
  <img src="assets/ccfa_figures/fig5_backbone_sensitivity.png" alt="Fig 5: 四套异构底座敏感性" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig6_conv_to_tool_cold_warm.png" alt="Fig 6: Conv->Tool 漂移与冷热迁移" width="880" />
</p>

### 5. 动态机制时序案例剖析（0.6B & Qwen3-4B）

<p align="center">
  <img src="assets/ccfa_figures/fig7_case_study_06b_timeline.png" alt="Fig 7: 0.6B 动态超越静态 Oracle 时序" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig8_case_study_4b_timeline.png" alt="Fig 8: Qwen3-4B 硬件接地与饥饿防护时序" width="880" />
</p>

### 6. Prefill / Decode 拆分分位剖面与有效吞吐帕累托前沿

<p align="center">
  <img src="assets/ccfa_figures/fig9_pd_goodput_pareto.png" alt="Fig 9: Goodput-ITL 帕累托前沿" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig10_pd_quantile_profile.png" alt="Fig 10: Prefill TTFT 与 Decode TPOT 独立分位分布" width="880" />
</p>

### 7. 三档并发 / 负载压力扫描（`0.45× / 0.65× / 0.80×`）与跨配置鲁棒性

<p align="center">
  <img src="assets/ccfa_figures/fig11_load_concurrency_sweep.png" alt="Fig 11: 三档并发/负载扫描" width="880" />
</p>

<p align="center">
  <img src="assets/ccfa_figures/fig12_cross_config_adaptation.png" alt="Fig 12: 跨配置鲁棒性（恶劣起点自救与 50ms SLO）" width="880" />
</p>

<details>
<summary><b>展开查看：控制面敏捷度对标、完整审计文件与补充合成实验</b></summary>

- **热切换敏捷度对标（0 重启 / 0 丢 KV / 0 失败）**：单次 6 旋钮热切换中位 IPC 耗时 **7.59–11.52 ms**（对比冷启动 SGLang `42–66 s` 提速 **3,918×–7,378×**）；官方 `DeepSeek-V4.1-Flash` 中位 API 响应 **5.85 s**（每 20m 约 **\$0.052**），官方 `DeepSeek-V4-Pro` 中位 **10.48 s**（ITL P99 `122.5 ms` 全场最低、$J_2 = 3.046$）。
- **全部最终审计 JSON**：[acl_unified_06b_audit.json](results/acl_final/acl_unified_06b_audit.json)、[v4_complete_t1_t4_audit.json](results/acl_final/v4_complete_t1_t4_audit.json)、[acl_zero_gpu_analysis.json](results/acl_final/acl_zero_gpu_analysis.json)、[pd_agility_audit.json](results/acl_final/pd_agility_audit.json)、[item2_sweep_xconfig_audit.json](results/acl_final/item2_sweep_xconfig_audit.json)、[backbone_deepseek_pro_audit.json](results/acl_final/backbone_deepseek_pro_audit.json)。
- **完整研发历程与总结**：[docs/PAPER_SUMMARY.md](docs/PAPER_SUMMARY.md)。
- **合成多阶段漂移 & ITL 2% 灵敏度补充**：[assets/synthetic_fixed_vs_cold.png](assets/synthetic_fixed_vs_cold.png)、[assets/synthetic_cold_vs_warm_mem_opt.png](assets/synthetic_cold_vs_warm_mem_opt.png)、[results/mooncake_itl2pct_audit.json](results/mooncake_itl2pct_audit.json)。

</details>

---

## 快速开始

```bash
# 1. 安装依赖并运行全部 63 项单元测试
git clone https://github.com/lxinchenl/sglang-online-tuner.git
cd sglang-online-tuner
pip install -r requirements.txt
python -m unittest discover -s online_tuner -t . -p "test_*.py"

# 2. 配置官方 DeepSeek API 或任意 OpenAI 兼容接口
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"

# 3. 对接已启动的 SGLang 服务运行 GuardTune
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_guardtune \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gpt --model deepseek-flash --probe-mixed \
  --memory-dir results/memory_cold
```

更多消融开关（`--no-verify` / `--no-probe` / `--no-pre-switch-refresh` / `--token-alpha`）与基线运行方式见 [online_tuner/BASELINES_README.md](online_tuner/BASELINES_README.md)。
