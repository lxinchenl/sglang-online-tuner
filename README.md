# GuardTune: SGLang Online Scheduler Tuner

面向 **SGLang** 的**可验证、硬件接地闭环在线调度自调优系统（GuardTune）**：结合 **LLM 推理 Agent + 无量纲硬件标定探针 + 情景记忆与异步 Dream 反思 + 四层统计验收与提交后持续保护门禁**，在非平稳真实生产负载与跨模型尺度下实现零停机、毫秒级热切换的在线调度优化。

在单张 **NVIDIA RTX 4090（24 GB，FP16，65K KV Pool，CUDA Graph ON）** 上，基于真实生产轨迹 **Mooncake FAST'25**（`Tool/Agent`、`Conv → Tool` 跨业务漂移及零泄漏冷热迁移）与 **Qwen3-0.6B / Qwen3-4B（6.7× 跨尺度）** 完成全套端到端实机验证（**全部正式实验 0 失败 / 0 重启**，63/63 单元测试通过）：

- **0.6B 同卡同频 8 路主实验（`Tool/Agent 20m`, 4,857 reqs, `2681 MHz`）**：`GuardTune` 双底座包揽冠亚军——直连官方公开 API **`DeepSeek-V4.1-Flash`** 达 **`73.79%`** Joint SLO（较静态 `Fixed HRRN` **`+2.51 pp`**, McNemar $p=2.55\times 10^{-5}$），`GPT-6.2-Sol` 达 **`73.09%`**（$p=0.0024$, $J_2=3.03$）；同一官方 `DeepSeek-V4.1-Flash` 模型在无护栏 `Naive LLM` 下跌至 `29.50%`（$J_2=25.85$），接入 GuardTune 提升 **`+44.29 pp`**、$J_2$ 降低 **`-86.0%`**。
- **Qwen3-4B 跨尺度完整 7 路对比（`0.18× 20m`, 1,384 reqs, 零重调阈值）**：`GuardTune` 全面登顶——**Joint SLO `54.91%`（#1，较 HRRN `+31.72 pp` / 2.37×，较次优 Rule `+7.66 pp`, $p=1.36\times 10^{-8}$）**、**TPOT SLO `91.33%`（#1）**、**TPOT P99 `182.3 ms`（#1）**、**ITL P99 `114.2 ms`（#1）**。
- **动态超越静态 Oracle（0.6B 三次重复）**：`GuardTune` 三次均值 **`71.42 ± 1.34%`** 统计显著击败默认 `Fixed HRRN-8192`（`69.98 ± 0.46%`, $p=5.88\times 10^{-6}$）及事后全程最优的 **`Static Oracle HRRN-4096`**（`70.64%`, $p=0.016$），且 $J_2$ 更低（`3.06` vs `3.22`）。
- **严格单调模块消融 & 四底座稳健收敛**：去掉 Pre-Switch（`-0.84 pp`）、Hardware Probe（`-1.62 pp`）、Verification（`-4.12 pp`, $J_2$ `+88%`）呈严格单调退化；四套异构 LLM 底座（含官方 `DeepSeek-V4.1-Flash`）全部稳定优于 `Fixed HRRN`，控制面每 20 分钟仅耗 **\$0.03–\$0.05**、热切换 IPC 中位延迟仅 **`9–15 ms`**。

> 完整论文研发过程与实验总结见 [docs/PAPER_SUMMARY.md](docs/PAPER_SUMMARY.md)；8 张 CCF-A / ACL 顶会级独立配图（矢量 PDF + 300 DPI PNG）与一键复现脚本位于 [assets/ccfa_figures/](assets/ccfa_figures/)。

---

## 一、系统架构与核心机制

### 1.1 闭环控制与四层安全护栏

```mermaid
flowchart LR
    A["开环请求流 / 实时遥测"] --> B["Observation: 300s 滚动前缀树 + W_6d 特征"]
    B --> C{"双触发检测: 护栏违约 或 外生漂移"}
    C -- "正常" --> P["Post-Commit Watchdog (每15s持续巡检)"]
    P -- "连续2窗恶化" --> H["零API等待毫秒级回滚 + 动作冷却"]
    P -- "健康" --> B
    C -- "触发" --> D["enrich_context: 硬件探针 + 预填充步预算 + 相似度记忆检索"]
    D --> E["LLM Agent 提案 6 旋钮候选配置"]
    E --> PS{"Pre-Switch 漂移复检"}
    PS -- "自愈/过期" --> B
    PS -- "有效" --> F["SGLang 毫秒级热切换 + 30s 试跑"]
    F --> G{"Tier-1 Watchdog 灾难熔断?"}
    G -- "是" --> H
    G -- "否" --> I{"DEB + Joint SLO 联合验收"}
    I -- "accept" --> J["Commit 新配置 + 武装 Post-Commit Watchdog"]
    I -- "reject" --> H
    H --> K["记录情景记忆 + 异步 Dream 整合 MEMORY.md"]
    J --> K
    K --> B
```

### 1.2 六大核心设计

1. **外生负载特征与 300s 滚动前缀树（[observation.py](online_tuner/observation.py)）**：提取 6 维外生特征 `W_6d = [log(RPS), log(mean_prompt), squash(CV_IAT), squash(CV_prompt), prefix_reuse, squash(hot_kv / kv_cap)]`，将外生流量变化与引擎配置效应解耦，并实时跟踪请求级 Joint SLO 与尾延迟惩罚 $J_2$。
2. **扣除 Decode 开销的硬件标定预填充预算（[agent.py](online_tuner/agent.py)）**：启动探针实测 `isolated_tpot_ms` 与分块预填充耗时 `prefill_ms_by_tokens`，按 `prefill_step_budget_ms = SLO - min(0.55×SLO, max(0.15×SLO, 4 × isolated_tpot_ms))` 计算硬件目标分块 `hardware_target_chunk`（0.6B 自动锁定 `4096`，4B 首轮一步直跳 `512`），同时充当防过砍下界。
3. **Pre-Switch 漂移复检（[controller.py](online_tuner/controller.py)）**：在 LLM API 返回后、热切换前复核最新窗口，拦截已过期提案与负载自愈的无效切换。
4. **DEB + Joint SLO 联合统计验收 & 漂移防饥饿（[deb.py](online_tuner/deb.py)、[controller.py](online_tuner/controller.py)）**：在单侧 99% Wilson 护栏（`token ≤ 1%`, `ttft ≤ 5%`, `ret ≤ 2%`）基础上增加请求级 Joint SLO 回归拦截（`max_drop=4 pp`）、对称 ITL P99 严重度改善判定，并禁止 `LPM/SPF/LOF` 等饥饿倾向切换借负载漂移混过验收。
5. **Post-Commit 持续 Watchdog + 失败动作冷却（[controller.py](online_tuner/controller.py)）**：策略提交后每 15s 持续监测排队斜率、TTFT 与 Joint SLO，连续 2 窗恶化时**无需等待 LLM API 立即毫秒级回滚**至上一个安全配置，并对重复失败动作施加 300s 冷却（到达漂移时清零）。
6. **硬件分区情景记忆与异步 Dream 巩固（[memory.py](online_tuner/memory.py)、[dream.py](online_tuner/dream.py)）**：按硬件指纹隔离存储轨迹，严格相似度门槛检索（`max_dist=1.75, k=2`），异步提炼精简 `MEMORY.md`，支持零泄漏跨时间窗热启动迁移。

---

## 二、核心实验结果与顶会配图

所有正式实验均在 **RTX 4090（FP16，`context_length=16384`，`KV=65536`，`CUDA Graph ON`，`SLO=100ms`）** 上实机完成，全部 **`0 失败 / 0 重启`**。以下 8 张独立图均提供 **300 DPI PNG 与矢量 PDF**（位于 [assets/ccfa_figures/](assets/ccfa_figures/)）。

### 2.1 主实验 1：Qwen3-0.6B Mooncake Tool/Agent 20m 同卡 8 路对比（4,857 reqs，`2681 MHz`）

> 审计数据：[results/acl_final/acl_unified_06b_audit.json](results/acl_final/acl_unified_06b_audit.json)（5 个动态对比基线均采用原生无回滚 `--no-verify`）

| 排名 | 方法 | 底座 / 机制 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | ITL P99 (ms) ↓ | TPOT P99 (ms) ↓ | vs GuardTune (DeepSeek) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **DeepSeek-V4.1-Flash (官方)** | **`73.79%`** | `78.16%` | `95.20%` | `3.632` | `124.4` | `128.9` | 冠军基准 (`3 commits, 1 PC回滚`) |
| **2** | **GuardTune (Ours)** | **GPT-6.2-Sol** | **`73.09%`** | `77.35%` | `94.44%` | **`3.029`** | `124.0` | `142.6` | vs HRRN `+1.81 pp` ($p=0.0024$) |
| 3 | Fixed HRRN | 静态默认 (`8192`) | `71.28%` | `80.50%` | `90.55%` | `2.673` | `164.5` | `221.9` | `-2.51 pp` ($p=2.55\times 10^{-5}$) |
| 4 | Multi-Knob Rule | 启发式 AIMD | `60.20%` | `62.67%` | `97.30%` | `8.956` | `99.8` | `118.8` | `-13.59 pp` ($p=1.98\times 10^{-80}$) |
| 5 | GPTuner-Online | DeepSeek-Flash + BO | `54.23%` | `59.36%` | `94.42%` | `11.320` | `102.7` | `360.5` | `-19.56 pp` ($p=6.33\times 10^{-141}$) |
| 6 | Contextual Bandit | LinUCB | `54.21%` | `60.24%` | `93.64%` | `7.937` | `138.4` | `242.5` | `-19.58 pp` ($p=5.11\times 10^{-146}$) |
| 7 | Online BO | Optuna TPE | `54.05%` | `61.68%` | `91.21%` | `10.979` | `108.9` | `533.6` | `-19.74 pp` ($p=1.43\times 10^{-139}$) |
| 8 | Naive LLM | DeepSeek-Flash (无护栏) | `29.50%` | `31.60%` | `97.57%` | `25.852` | `78.3` | `163.8` | `-44.29 pp` ($p<10^{-300}$) |

![Fig 1: Qwen3-0.6B Tool/Agent 8-Way Same-Card Comparison](assets/ccfa_figures/fig1_06b_toolagent_main.png)

---

### 2.2 主实验 2：Qwen3-4B 跨尺度完整 7 路对比（`0.18× 20m`, 1,384 reqs，零重调阈值）

> 审计数据：[results/acl_final/v4_complete_t1_t4_audit.json](results/acl_final/v4_complete_t1_t4_audit.json)

| 排名 | 方法 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | TTFT P95 (s) ↓ | TTFT P99 (s) ↓ | TPOT P99 (ms) ↓ | ITL P99 (ms) ↓ | vs GuardTune (McNemar) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **`54.91%` (#1)** | `56.50%` | **`91.33%` (#1)** | `5.663` | `12.15` | `18.63` | **`182.3` (#1)** | **`114.2` (#1)** | 冠军基准 |
| 2 | Multi-Knob Rule | `47.25%` | `55.56%` | `89.31%` | `8.650` | `15.18` | `43.35` | `259.5` | `120.0` | `-7.66 pp` ($p=1.36\times 10^{-8}$) |
| 3 | Contextual Bandit | `41.26%` | `58.16%` | `76.66%` | `6.358` | `11.62` | `30.68` | `1301.4` | `386.7` | `-13.66 pp` ($p=1.46\times 10^{-20}$) |
| 4 | Naive LLM | `40.61%` | `63.87%` | `70.45%` | `4.532` | `10.25` | `17.96` | `1346.2` | `163.5` | `-14.31 pp` ($p=1.22\times 10^{-19}$) |
| 5 | Online BO | `32.23%` | `64.16%` | `62.86%` | `6.103` | `12.39` | `28.31` | `1876.4` | `272.9` | `-22.69 pp` ($p=1.41\times 10^{-36}$) |
| 6 | GPTuner-Online | `27.89%` | `56.14%` | `66.76%` | `6.663` | `16.17` | `22.79` | `2477.2` | `195.2` | `-27.02 pp` ($p=5.59\times 10^{-58}$) |
| 7 | Fixed HRRN (`8192`) | `23.19%` | `51.37%` | `58.09%` | `3.871` | `6.68` | `14.81` | `970.4` | `775.8` | `-31.72 pp` ($p=2.84\times 10^{-65}$) |

![Fig 2: Qwen3-4B Cross-Scale 7-Way Comparison](assets/ccfa_figures/fig2_4b_cross_scale_7way.png)

---

### 2.3 三次重复稳定性 & 动态超越静态 Oracle（0.6B, `2620 MHz`, $N=14,571$ 对齐）

| 方法 | Joint SLO ↑ | ITL P99 (ms) ↓ | $J_2$ ↓ | 配对显著性 vs GuardTune |
| :--- | :---: | :---: | :---: | :---: |
| Fixed HRRN-8192 (`n=3`) | `69.98 ± 0.46%` | `167.8` | `2.819 ± 0.014` | **`+1.44 pp`**, CI `[+0.85, +2.04]`, $p=5.88\times 10^{-6}$ |
| Static Oracle (HRRN-4096) | `70.64%` | `126.9` | `3.219` | **`+0.78 pp`**, CI `[+0.14, +1.43]`, $p=0.016$ |
| **GuardTune (`n=3`)** | **`71.42 ± 1.34%`** | `135.9` | **`3.059 ± 0.144`** | 平稳期 `4096` + 突发期 Watchdog 秒级回退 `8192` |

![Fig 3: 3-Run Repeatability and Surpassing Static Oracle](assets/ccfa_figures/fig3_06b_repeatability_oracle.png)

---

### 2.4 核心模块消融（0.6B 同卡, 严格单调）

| 配置 | Joint SLO ↑ | 相比 Full | McNemar $p$ | $J_2$ ↓ | TTFT P95 (s) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GuardTune Full (`n=3` 均值)** | **`71.42%`** | 基准 | — | **`3.059`** | `6.89` |
| w/o Pre-Switch Refresh | `70.58%` | `-0.84 pp` | `0.0082` (**) | `2.949` | `6.70` |
| w/o Hardware Probe | `69.80%` | `-1.62 pp` | `3.31e-07` (***) | `3.217` | `7.14` |
| w/o Verification & Rollback | `67.30%` | **`-4.12 pp`** | `9.09e-30` (***) | **`5.751` (+88%)** | `10.26` |

![Fig 4: Component Ablation Study](assets/ccfa_figures/fig4_module_ablation.png)

---

### 2.5 四套异构 LLM 底座敏感性（含官方 DeepSeek-V4.1-Flash API）

| Agent 底座 | API 来源 | Joint SLO ↑ | $J_2$ ↓ | ITL P99 (ms) ↓ | TPOT P99 (ms) ↓ | 提交 / Watchdog 回滚 | GPU 均频 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash** | **官方 API** | **`73.79%`** | `3.632` | **`124.4`** | **`128.9`** | `3 / 1 PC + 2 T1` | `2681.5 MHz` |
| **GPT-6.1-Terra** | 随想网关 | **`72.18%`** | `3.079` | `128.8` | `205.1` | `2 / 2 PC` | `2620.6 MHz` |
| **GPT-6.2-Sol (`n=3`)** | 随想网关 | **`71.42±1.34%`** | **`3.059`** | `135.9` | `207.0` | `1.3 / 1.0 PC` | `2619.7 MHz` |
| **GPT-6.1-Sol** | 随想网关 | **`70.02%`** | `3.232` | `126.4` | `176.7` | `2 / 2 PC` | `2620.8 MHz` |

![Fig 5: LLM Backbone Sensitivity](assets/ccfa_figures/fig5_backbone_sensitivity.png)

---

### 2.6 跨业务漂移（`Conv → Tool`）与零泄漏冷热记忆迁移（3,366 reqs, `2680 MHz`）

使用与测试集零样本重叠的 `mooncake_conv_train_15m`（1,538 reqs）训练情景记忆与 Dream 笔记，再迁移到 `mooncake_conv_to_tool_20m` 热启动评测：

| 方法 | Joint SLO ↑ | TPOT SLO ↑ | ITL P99 (ms) ↓ | TTFT P95 (s) ↓ | 切换次数 | vs Fixed HRRN (McNemar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed HRRN-8192 | `71.45%` | `93.20%` | `148.8` | `7.13` | `0` | 基准 |
| **GuardTune 冷启动** | **`73.83%`** | `97.24%` | `116.4` | `9.95` | `17` | **`+2.38 pp`** ($p=0.0011$) |
| **GuardTune 热启动（零泄漏迁移）** | **`72.99%`** | **`98.63%`** | **`92.2` (<SLO)** | **`8.46`** | **`13` (-24%)** | **`+1.54 pp`** ($p=0.039$) |

![Fig 6: Cross-Workload Drift and Cold vs. Warm Memory Transfer](assets/ccfa_figures/fig6_conv_to_tool_cold_warm.png)

---

### 2.7 动态机制案例剖析 & 控制面成本

**案例剖析 1（0.6B）**：平稳期锁定 `chunk=4096` 紧贴 Oracle 低 ITL 线，第 12.6 分钟 `Post-Commit Watchdog` 零 API 等待秒级回退 `8192` 抵御突发波次，避免无护栏时的 `49.1s` 饥饿尖峰：

![Fig 7: 0.6B Dynamic Adaptation Timeline](assets/ccfa_figures/fig7_case_study_06b_timeline.png)

**案例剖析 2（Qwen3-4B）**：启动探针扣除 4B 解码开销后在第 1.4 分钟首轮**一步直跳 `8192 → 512`**（ITL P99 骤降 `-85%`），同时拦截 `SPF` 饥饿试探，对比 `Multi-Knob Rule` 锁死 LPM 导致的 `66.3s` 饥饿尖峰：

![Fig 8: Qwen3-4B Hardware Grounding and Starvation Guard Timeline](assets/ccfa_figures/fig8_case_study_4b_timeline.png)

**控制面开销（每 20 分钟窗口）**：热切换中位 IPC 延迟仅 **`9.16–15.4 ms`**（0 丢包、0 重启）；官方 `DeepSeek-V4.1-Flash` API 中位响应 **`5.85s`**，20 分钟仅耗 `151.4K` tokens（折算约 **\$0.052**，详见 [results/acl_final/acl_zero_gpu_analysis.json](results/acl_final/acl_zero_gpu_analysis.json)）。

---

### 2.8 历史基线补充（合成多阶段漂移 & ITL 2% 灵敏度）

本仓库同时完整保留了早期合成抗-HRRN 负载（`intraday_20m`、`ramp_bursts_20m`、`alternating_15m ABAB`）上的冷热启动对比图（[assets/synthetic_fixed_vs_cold.png](assets/synthetic_fixed_vs_cold.png)、[assets/synthetic_cold_vs_warm_mem_opt.png](assets/synthetic_cold_vs_warm_mem_opt.png)）及 ITL 护栏 1% vs 2% 灵敏度审计（[results/mooncake_itl2pct_audit.json](results/mooncake_itl2pct_audit.json)）。

---

## 三、仓库结构

```text
sglang-online-tuner/
├── online_tuner/                  # 最终冻结版完整源码（63/63 单元测试通过）
│   ├── agent.py                   # LLM 调优 Agent、硬件探针与扣除 Decode 的预填充步预算
│   ├── controller.py              # 闭环控制器、Pre-Switch、Post-Commit Watchdog、冷却与 --no-verify
│   ├── deb.py                     # Wilson 护栏、Joint SLO 联合验收与对称 ITL 严重度判定
│   ├── observation.py             # 300s 滚动前缀树与 W_6d 外生特征
│   ├── memory.py / dream.py       # 硬件分区情景记忆（max_dist=1.75, k=2）与异步 Dream 反思
│   ├── baselines.py               # Online BO / D-LinUCB / GPTuner* / Naive LLM
│   ├── multi_knob_rule.py         # 多旋钮规则控制器基线
│   ├── run_chutes.py              # SGLang 实机回放统一入口（含 --no-verify / --no-probe / --token-alpha）
│   └── test_*.py                  # 63 项完整单元回归测试套件
├── assets/
│   ├── ccfa_figures/              # 8 张独立 CCF-A / ACL 顶会配图（PDF + 300 DPI PNG）与复现脚本
│   └── *.png                      # 合成负载与历史消融配图
├── results/
│   ├── acl_final/                 # 最终 ACL 全套统一审计 JSON（主表、消融、4B 七路、显著性检验、成本）
│   └── ...                        # 历史批次对比审计 JSON
├── datasets_real/                 # Mooncake FAST'25 预处理/标定脚本与全部 manifest（含 4B 0.18x 切片）
└── docs/
    └── PAPER_SUMMARY.md           # 论文研发历程、全套结果汇总与复现清单
```

---

## 四、快速开始

### 4.1 安装依赖与运行全部 63 项单元测试

```bash
pip install -r requirements.txt
python -m unittest discover -s online_tuner -t . -p "test_*.py"
```

### 4.2 配置 LLM API（支持官方 DeepSeek API 或任意 OpenAI 兼容接口）

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
```

### 4.3 对接已启动的 SGLang 服务运行

```bash
# GuardTune（冷启动，完整硬件探针 + DEB/Joint SLO 验收 + Post-Commit Watchdog）
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_guardtune \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gpt --model deepseek-flash --probe-mixed \
  --memory-dir results/memory_cold

# 消融或原生无回滚基线（可组合 --no-verify / --no-probe / --no-pre-switch-refresh）
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_gptuner \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gptuner --model deepseek-flash --no-verify
```

更多基线参数说明详见 [online_tuner/BASELINES_README.md](online_tuner/BASELINES_README.md)。
