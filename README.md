# SGLang Online Scheduler Tuner

面向 **SGLang** 的**闭环在线调度参数自调优系统**（LLM 推理 Agent + 硬件解耦探针 + 统计护栏与回滚门禁 + 硬件分区情景记忆与 Dream 反思）。

在单张 RTX 4090（`Qwen3-0.6B` FP16，`65K KV`，CUDA Graph ON）上，系统基于**真实生产轨迹 Mooncake FAST'25** 与**多阶段非平稳合成负载**完成端到端实机验证：
- 在两套真实生产流量（`Tool/Agent 20m` 与 `Conv→Tool 20m`）上，**请求级联合 SLO 达标率（TTFT & TPOT 同时达标）双双夺得全 7 组第 1**（`75.09%`、`74.15%`），超越静态 `Fixed HRRN`（`+2.1 ~ +3.0 pp`）；
- 相对 5 个**无回滚原生基线**（Naive LLM / Online BO / D-LinUCB / GPTuner* / Rule-Based），**全量 $J_2$ 降低 27%–92%（1.4×–12.4× 优势）**，联合 SLO 达标率领先 **`+6.7 ~ +54.3 pp`**；
- 将本文的 **DEB + Watchdog 在线验证回滚门禁** 作为可插拔护栏套给任意外部学习/LLM 基线，可为对手挽回至多 **`+31.4 pp`** 联合 SLO 达标率（`Tool/Agent` 上 **5/5 全正增益**），大幅抑制在线探索失控。

> 本仓库保存最终定稿版源码（来自 `experiments/paper_experiment`，已包含全部记忆优化、回滚消融开关 `--no-verify` 及可配置 ITL 护栏开关 `--token-alpha`）、全部核心实验审计 JSON 与可视化结果图。

---

## 一、算法架构与核心设计

### 1.1 整体闭环流程

```mermaid
flowchart LR
    A["开环请求流 / 实时遥测"] --> B["Observation: 300s 滚动前缀树 + W_6d 特征"]
    B --> C{"双触发检测: 护栏违约 或 外生漂移"}
    C -- "正常" --> B
    C -- "触发" --> D["enrich_context: 硬件探针 + 无量纲比率 + 相似度记忆检索"]
    D --> E["Agent (LLM / Baseline) 提案 6 旋钮候选配置"]
    E --> F["SGLang 毫秒级热切换 + 30s 试跑"]
    F --> G{"Tier-1 Watchdog 灾难熔断?"}
    G -- "是" --> H["立即回滚到安全基线"]
    G -- "否" --> I{"DEB 三层统计验收"}
    I -- "accept (repair / gain / non_degraded / severity_gain)" --> J["Commit 新配置并写入情景记忆"]
    I -- "reject (new_breach / j2_regression / still_breached)" --> H
    H --> K["记录经验 + 周期性异步 Dream 整合 MEMORY.md"]
    J --> K
    K --> B
```

### 1.2 可热切换的 6 个调度旋钮

通过 SGLang `/schedule_policy_switch` 在调度迭代间隙毫秒级热生效（受启动期上限约束，`--auto-actions` 自动从 `/server_info` 派生档位）：

| 旋钮 | 作用 | 示例档位（65K CG-ON） |
| :--- | :--- | :--- |
| `schedule_policy` | 等待队列排序策略 | `fcfs`, `spf`, `hrrn`, `lpm`, `lof` |
| `chunked_prefill_size` | 分块 Prefill 大小（控制 Prefill 对 Decode 的抢占时长） | `512` – `8192` |
| `max_prefill_tokens` | 单批最大 Prefill token 预算 | `2048` – `16384` |
| `max_running_requests` | 最大并发运行请求数（防 KV 池过载与 Retract 风暴） | `16` – `256` |
| `enable_mixed_chunk` | 混批 Prefill 与 Decode | `True`, `False`（单卡默认建议保持 `True`） |
| `radix_eviction_policy` | Radix 前缀缓存驱逐策略 | `lru`, `lfu` |

### 1.3 五大核心机制

1. **外生负载特征与 300s 滚动前缀树（[observation.py](online_tuner/observation.py)）**
   - 构造 6 维外生特征向量 $W_{6d} = [\log(\text{RPS}),\, \log(\bar{L}_{\text{in}}),\, \text{squash}(\text{CV}_{\text{IAT}}),\, \text{squash}(\text{CV}_{L}),\, \text{prefix\_reuse},\, \text{squash}(\text{hot\_kv} / C_{\text{kv}})]$，将“外部流量变化”与“引擎自身配置导致的延迟变化”解耦。
   - 实时计算单条请求长度归一化首字延迟与窗口综合目标：
     $$S_i = \frac{\mathrm{TTFT}_i}{1 + L_i / 20000}, \qquad J_2 = \sqrt{\frac{1}{N}\sum_{i=1}^{N} S_i^2}$$
     （在真实 trace 离线审计中同时汇报原始 TTFT RMS `j2` 与严格归一化 `j2_norm`、以及请求级联合 SLO 达标率。）

2. **硬件解耦启动探针与无量纲比率（[agent.py](online_tuner/agent.py)）**
   - 启动时执行轻量探针测量空载单步解码延迟 `isolated_tpot_ms`、各 `chunk` 档位的 Prefill 耗时 `prefill_ms_by_tokens`，可选执行 `mixed_chunk` 探针（`--probe-mixed`），并生成硬件指纹（如 `qwen3-0.6b_float16_tp1_kv65536_cg1`）。
   - 向 Agent 输入无量纲派生比率（`tpot_ratio`、`itl_to_slo`、`current_chunk_prefill_to_slo`、`chunk_down_saving_pct`、`rung_neighbors`、`effective_max_running_down`），避免硬编码特定 GPU 速度阈值。

3. **Tier-1 Watchdog 灾难熔断 + DEB 三层统计验收（[deb.py](online_tuner/deb.py)、[controller.py](online_tuner/controller.py)）**
   - **三项单侧 99% Wilson 下界护栏**（默认门槛 `ALPHA`）：
     - `token`: ITL $> \text{slo\_ms}$ 的 token 间隔占比 $\le 1\%$（可通过 `--token-alpha` 调整）
     - `ttft`: $S_i > 2$ 的请求占比 $\le 5\%$
     - `ret`: 活跃请求被抢占（Retract）占比 $\le 2\%$
   - **试跑验收规则（DEB）**：支持 `repair`（消除违约且未发生严重 $J_2$ 回归）、`gain`（双合规下 $J_2$ 降幅 $\ge 10\%$）、`non_degraded`（双合规容忍带内保留）、`severity_gain`（双违约下综合违约严重度下降 $\ge 20\%$，或 `ttft` 违约下 $J_2$ 下降 $\ge 20\%$，或抢占风暴大幅缓解 `retract_relief`）。
   - **相对 $J_2$ 回归天花板**：修复验收要求 $J_{2,\text{new}} \le \max(1.25 J_{2,\text{old}},\, J_{2,\text{old}} + 0.20)$；试跑期间一旦触发 **Watchdog**（ITL 飙升 / 排队斜率发散 / 抢占速率激增）立即中止并回滚。

4. **硬件分区情景记忆与异步 Dream 反思（[memory.py](online_tuner/memory.py)、[dream.py](online_tuner/dream.py)）**
   - 基于 41 份历史 `episodes.jsonl` 的经验阈值扫描，将相似度检索收紧为 **`max_dist = 1.75, k = 2`**，并屏蔽旧版无门槛 `history.nearest` 回退，**跨工况噪声从 `37.0%` 降至 `0.0%`（F1 = `1.000`）**。
   - 精简长期笔记预算（`MAX_MEMORY_LINES = 80`，`MAX_MEMORY_CHARS = 3200`），热启动总 Token 消耗较旧版下降 **45%–74%**。
   - 修正 `Dream` 提示词对 `still_breached` 的归因：弱/非结论性回滚不会错误封禁有效旋钮或方向。

5. **公平统一的论文基线矩阵与可逆消融开关（[baselines.py](online_tuner/baselines.py)、[multi_knob_rule.py](online_tuner/multi_knob_rule.py)）**
   - 接入 4 类论文级基线：`Online BO`（滑动窗口 Optuna-TPE）、`D-LinUCB`（非平稳遗忘因子 $\gamma=0.85$）、`GPTuner*`（VLDB'24 范式：启动 1 次 LLM 知识剪枝 + 3 个热起点 + Coarse-to-Fine BO）、`Naive LLM`（零样本裸大模型），以及动态适配 `ACTIONS` 档位的 `Rule-Based` 多旋钮规则控制器。
   - 提供 **`--no-verify`** 开关：默认开启本文完整 DEB + Watchdog 回滚；传入 `--no-verify` 时基线切换为开环 `DirectApply`（仍保留 30s 真实观测反馈与零 180s 锁死），用于严格对比「无回滚原生基线 vs 接入本文验证回滚门禁」。

---

## 二、核心实验结果

所有实验均在 **RTX 4090（`Qwen3-0.6B` FP16，`context_length=16384`，`KV=65536`，`max_running=256`，`chunk=8192`，`max_prefill=16384`，`CUDA Graph ON`，`SLO=100ms`）** 上实机开环回放完成，全部结果组 **`0 失败 / 0 重启`**。LLM 统一使用 `gpt-6.2-sol`。

> **SLO 达标率口径**：
> - **TTFT SLO 达标率**：$S_i = \mathrm{TTFT}_i / (1 + L_i / 20000) \le 2.0$ 的请求占比；
> - **Decode TPOT SLO 达标率**：$\mathrm{TPOT}_i \le 100\text{ ms}$ 的请求占比；
> - **联合 SLO 达标率（Joint SLO / Goodput）**：单条请求**同时满足** TTFT SLO 与 TPOT SLO 的占比。

### 2.1 真实生产流量主实验 1：Mooncake Tool/Agent 20m（4,857 reqs）

源轨迹：[Mooncake FAST'25](https://github.com/kvcache-ai/Mooncake/tree/a91955fbae25cdc41fbb768bd75700a100e917cf/FAST25-release/traces) `toolagent_trace.jsonl` `[25:00, 38:00)`，`rate_scale=0.65`，过滤超 16K 请求（同卡 `2731–2734 MHz`）。

| 方法 | 全量 J2 ↓ | TTFT P50 / P95 / P99 (s) ↓ | E2E P95 / P99 (s) ↓ | TPOT P99 (ms) ↓ | ITL P99 (ms) ↓ | TTFT SLO ↑ | TPOT SLO ↑ | **联合 SLO ↑** | 切换次数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed HRRN（静态默认） | 2.539 | 0.74 / 5.97 / 9.72 | 10.17 / 16.22 | 220.8 | 161.5 | 82.42% | 89.60% | 72.12% | 0 |
| **Ours (Cold · 本文)** | **2.938** | **0.70 / 6.62 / 11.27** | **11.21 / 18.15** | **148.8** | 119.0 | **79.21%** | 94.38% | **75.09%（第 1）** | **11** |
| GPTuner*（带回滚） | 3.678 | 0.89 / 8.78 / 12.58 | 12.91 / 19.12 | 409.8 | 121.3 | 71.26% | 92.98% | 64.85% | 18 |
| D-LinUCB（带回滚） | 5.401 | 0.77 / 11.06 / 26.51 | 14.90 / 27.58 | 247.1 | 146.2 | 75.01% | 90.22% | 66.05% | 18 |
| Online BO（带回滚） | 7.300 | 0.77 / 15.38 / 37.78 | 18.58 / 38.24 | 499.7 | 150.3 | 75.23% | 88.53% | 65.20% | 21 |
| Rule-Based（带回滚） | 8.116 | 0.86 / 20.48 / 33.57 | 21.49 / 34.89 | 123.8 | 99.3 | 66.58% | 97.30% | 64.50% | 38 |
| Naive LLM（带回滚） | 38.294 | 40.75 / 58.39 / 63.32 | 61.81 / 67.96 | 140.5 | 65.2 | 28.39% | 98.64% | 27.14% | 17 |

![Mooncake Tool/Agent 20m 七方同卡对决](assets/mooncake_toolagent_7way.png)

**无回滚对比与验证门禁消融（Tool/Agent 20m）**：

| 基线算法 | 无回滚 J2 → 带回滚 J2 | J2 变化 | 无回滚联合 SLO → 带回滚联合 SLO | **联合 SLO 增益** |
| :--- | :---: | :---: | :---: | :---: |
| Online BO | `12.313 → 7.300` | **-40.7%** | `50.11% → 65.20%` | **+15.1 pp** |
| GPTuner* | `6.519 → 3.678` | **-43.6%** | `51.82% → 64.85%` | **+13.0 pp** |
| Naive LLM | `36.284 → 38.294` | +5.5% | `20.84% → 27.14%` | **+6.3 pp** |
| Rule-Based | `8.424 → 8.116` | **-3.7%** | `59.11% → 64.50%` | **+5.4 pp** |
| D-LinUCB | `4.024 → 5.401` | +34.2% | `65.00% → 66.05%` | **+1.0 pp** |

> 去掉回滚后，5 个基线全量 J2 较 Ours 差 **1.37×–12.35×**、联合 SLO 落后 **-10.1 ~ -54.3 pp**；接入本文验证回滚门禁后，**5/5 基线的联合 SLO 达标率一致提升**。

![Mooncake Tool/Agent 20m 无回滚对比与消融](assets/mooncake_toolagent_noverify_ablation.png)

---

### 2.2 真实跨业务突变主实验 2：Mooncake Conv 10m → Tool/Agent 10m（3,366 reqs）

前 10 分钟为 `conversation_trace` `[10:00, 16:30)`（低前缀复用 ~8.7%、长输出 ~335 tok），`t=600s` 突变为 `toolagent_trace` `[32:00, 38:30)`（高前缀复用 ~53%、高并发）（同卡 `2730–2733 MHz`）。

| 方法 | 全量 J2 ↓ | Conv / Tool J2 ↓ | TTFT P95 (s) ↓ | E2E P99 (s) ↓ | TPOT P99 (ms) ↓ | Tool ITL P99 (ms) ↓ | **联合 SLO (ALL / Tool) ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed HRRN（静态默认） | 3.160 | 1.891 / 3.522 | 7.06 | 18.73 | 212.9 | 162.4 | 72.07% / 64.98% |
| **Ours (Cold · 本文)** | **3.525** | **1.869** / 3.975 | **7.90** | 19.92 | **144.8** | **112.7 (-30.6%)** | **74.15% / 67.88%（双第 1）** |
| Naive LLM（带回滚） | 3.585 | 1.931 / 4.037 | 7.95 | 19.07 | 231.1 | 147.0 | 70.08% / 62.27% |
| Online BO（带回滚） | 3.879 | 1.895 / 4.401 | 8.71 | 19.97 | 184.7 | 133.2 | 66.93% / 58.27% |
| GPTuner*（带回滚） | 4.716 | 1.898 / 5.410 | 11.45 | 22.88 | 273.3 | 91.8 | 68.75% / 60.84% |
| D-LinUCB（带回滚） | 8.712 | 1.888 / 10.158 | 19.36 | 41.68 | 229.2 | 164.4 | 66.67% / 57.53% |
| Rule-Based（带回滚） | 10.036 | 2.067 / 11.709 | 27.26 | 42.21 | 133.3 | 107.3 | 64.26% / 55.48% |

![Mooncake Conv→Tool 20m 七方同卡对决](assets/mooncake_conv2tool_7way.png)

**无回滚对比与验证门禁消融（Conv→Tool 20m）**：

| 基线算法 | 无回滚 J2 → 带回滚 J2 | J2 变化 | 无回滚联合 SLO → 带回滚联合 SLO | **联合 SLO 变化** |
| :--- | :---: | :---: | :---: | :---: |
| Naive LLM | `26.746 → 3.585` | **-86.6%** | `38.65% → 70.08%` | **+31.4 pp** |
| Online BO | `11.435 → 3.879` | **-66.1%** | `60.55% → 66.93%` | **+6.4 pp** |
| GPTuner* | `9.513 → 4.716` | **-50.4%** | `54.46% → 68.75%` | **+14.3 pp** |
| D-LinUCB | `9.631 → 8.712` | **-9.5%** | `67.47% → 66.67%` | -0.8 pp |
| Rule-Based | `8.603 → 10.036` | +16.7% | `63.37% → 64.26%` | **+0.9 pp** |

> 去掉回滚后，全部 5 个对手 J2 较 Ours 恶化 **2.44×–7.59×**，彻底揭示此前 `Naive LLM` 在带回滚模式下“看似接近”（`3.585`）实为被本文 DEB 门禁强行救回 8 次的结果。

![Mooncake Conv→Tool 20m 无回滚对比与消融](assets/mooncake_conv2tool_noverify_ablation.png)

---

### 2.3 ITL 护栏灵敏度验证（1% 默认 vs 2% 放宽）

通过可逆参数 `--token-alpha 0.02` 验证放宽 ITL 违约率门槛的效果（源码默认仍保持 `0.01 = 1%`）：

| 数据集 | ITL 护栏 | 全量 J2 ↓ | ITL P99 (ms) ↓ | TPOT P99 (ms) ↓ | **联合 SLO ↑** | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Tool/Agent 20m | **1%（默认）** | **2.938** | **119.0** | **148.8** | **75.09%** | 精准切入 `chunk=4096`，夺得联合 SLO 第 1 |
| Tool/Agent 20m | 2%（放宽） | 3.148 | 157.1 | 224.9 | 70.70% (-4.4 pp) | 门槛高于 HRRN 自身 1.83%，护栏失效 |
| Conv→Tool 20m | **1%（默认）** | **3.525** | **109.9 (Tool 112.7)** | **144.8** | **74.15% (Tool 67.88%)** | 稳态零误切，突变后压降解码长尾 -30.6% |
| Conv→Tool 20m | 2%（放宽） | 3.725 | 145.9 (Tool 163.3) | 212.2 | 70.59% (-3.6 pp) | 全程 `0 commits`，退回 HRRN 解码长尾 |

> 详见审计文件 [results/mooncake_itl2pct_audit.json](results/mooncake_itl2pct_audit.json)。该结果反向印证了默认 **`1%` ITL 护栏** 的必要性。

---

### 2.4 多阶段合成抗-HRRN 负载：静态基线对比与记忆优化冷热启动

在包含明显阶段切换与 KV Retract 风暴的三套 CG-ON 合成数据集（`intraday_20m`、`ramp_bursts_20m`、`alternating_15m ABAB`）上：

1. **冷启动 vs 固定静态基线（FCFS / HRRN）**：
   - `intraday_20m`（7,801 reqs）：相对 `Fixed HRRN` **J2 -18.0%（`61.00 → 50.04`）**、`E2E P95 -19.0%`、`Retract -21.7%（359 → 281）`
   - `ramp_bursts_20m`（8,635 reqs）：相对 `Fixed HRRN` **J2 -1.3%（`23.91 → 23.60`，vs FCFS -39.8%）**、`E2E P99 -23.4%`、`Retract -19.1%（236 → 191）`
   - `alternating_15m ABAB`（8,242 reqs）：相对 `Fixed HRRN` **J2 -19.1%（`99.75 → 80.73`）**、`A2 ITL P99 -29.0%（117.7 → 83.6 ms）`

![合成负载固定策略 vs 冷启动对比](assets/synthetic_fixed_vs_cold.png)

2. **记忆检索优化版冷启动 vs 热启动（`max_dist=1.75, k=2`，瘦身 `MEMORY.md`，`Dream` 归因修正）**：
   - `alternating_15m ABAB`：Cold `91.51` → **Warm `62.55`（J2 -31.6%）**、`E2E P99 -60.0%`、`TPOT P99 -75.1%`、`Retract 600 → 110（-81.7%）`、API 均值 `29.3s → 14.6s`
   - `ramp_bursts_20m`：Cold `25.98` → **Warm `24.34`（J2 -6.3%）**、`E2E P99 -18.4%`、`Retract -14.2%`、`3 commits vs 0`
   - `intraday_20m`：Warm 在 R1（`-5.5%`）与 R2（`-9.1%`）均胜出，全量 `33.27` vs Cold `31.34`（`+6.1%`），API 均值 `20.2s → 17.3s`

![记忆优化版冷启动 vs 热启动对比](assets/synthetic_cold_vs_warm_mem_opt.png)

---

## 三、仓库结构

```text
sglang-online-tuner/
├── online_tuner/                  # 最终定稿版完整源码（54/54 单元测试通过）
│   ├── agent.py                   # LLM 调优 Agent、硬件探针与无量纲提示词
│   ├── controller.py              # 闭环控制器、DEB、Watchdog 与 --no-verify 开关
│   ├── deb.py                     # Wilson 单侧 99% 下界护栏与三层验收（含 --token-alpha）
│   ├── observation.py             # 300s 滚动前缀树与 W_6d 外生特征
│   ├── memory.py                  # 硬件分区情景记忆（max_dist=1.75, k=2）
│   ├── dream.py                   # 异步 Dream 反思与 MEMORY.md 整合
│   ├── baselines.py               # Online BO / D-LinUCB / GPTuner* / Naive LLM
│   ├── multi_knob_rule.py         # 多旋钮规则控制器基线
│   ├── run_chutes.py              # SGLang 实机回放统一入口
│   ├── test_*.py                  # 完整单元测试套件
│   └── BASELINES_README.md        # 基线参数与运行命令详解
├── datasets_real/                 # Mooncake FAST'25 预处理/标定脚本与 manifest（不含 >100MB 原始轨迹）
├── results/                       # 全部实验审计 JSON（含 7 方对比、无回滚消融、SLO 达标率、ITL 2% 验证）
└── assets/                        # 6 张核心结果与消融图
```

> 参考基线论文仓库：
> - [SolidLao/GPTuner](https://github.com/SolidLao/GPTuner)（VLDB 2024）
> - [InseeFrLab/auto-tuning-vllm](https://github.com/InseeFrLab/auto-tuning-vllm)（Optuna-TPE）

---

## 四、快速开始

### 4.1 安装依赖与运行单元测试

```bash
pip install -r requirements.txt
python -m unittest discover -s online_tuner -t . -p "test_*.py"
```

### 4.2 配置 LLM API

通过环境变量或 `~/.config/sglang-online-tuner/openai.ini` 配置（切勿将密钥提交到仓库）：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

### 4.3 准备 Mooncake 回放数据

从 [Mooncake FAST'25 release](https://github.com/kvcache-ai/Mooncake/tree/a91955fbae25cdc41fbb768bd75700a100e917cf/FAST25-release/traces) 下载 `conversation_trace.jsonl` 与 `toolagent_trace.jsonl` 后，按 `datasets_real/prepare_mooncake.py` 生成对应 20 分钟标准回放（SHA-256 与各阶段切分见 `datasets_real/*/manifest.json`）。

### 4.4 对接已启动的 SGLang 服务运行

```bash
# 本文方法（冷启动，默认 1% ITL 护栏 + 完整 DEB/Watchdog 验证回滚）
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_ours_cold \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gpt --model gpt-6.2-sol --probe-mixed \
  --memory-dir results/memory_cold

# 论文基线（加 --no-verify 可切换为无回滚开环 DirectApply）
python -u -m online_tuner.run_chutes \
  --trace datasets_real/mooncake_toolagent_20m/stream.jsonl \
  --root results/run_gptuner \
  --url http://127.0.0.1:30103 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions \
  --kv-capacity 65536 --slo-ms 100 --duration 1200 \
  --agent-mode gptuner --model gpt-6.2-sol --gptuner-coarse-budget 6 --probe-mixed
```

更多基线模式（`bo` / `bandit` / `gptuner` / `naive_llm` / `rule`）详见 [online_tuner/BASELINES_README.md](online_tuner/BASELINES_README.md)。
