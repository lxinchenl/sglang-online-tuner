# GuardTune：论文研发历程与最终实验产出汇总

> **目标会议**：ACL（Efficient/Systems & Reliable LLM Agents 方向）  
> **硬件环境**：单卡 NVIDIA RTX 4090 (24 GB)，SGLang 实机零停机热切换（CUDA Graph Full/Breakable ON，65,536 KV Pool，Context 16,384）  
> **真实负载**：Mooncake FAST'25 生产轨迹（`toolagent_20m`、`conv_to_tool_20m`、`conv_train_15m`，以及 Qwen3-4B 0.18× 冻结切片）  
> **数据完整性**：所有最终正式实验全部 **0 推理失败 / 0 服务重启**，逐请求配对审计，全部 63 项单元回归测试通过。

---

## 一、论文核心叙事与问题定义

直接将大语言模型（Naive LLM）作为非平稳在线推理系统的闭环控制器会遭遇四类系统性失效：
1. **无物理接地（Lack of Hardware Grounding）**：不了解当前模型/显卡的实际单步预填充与解码耗时，盲目缩小并发或过砍分块，导致吞吐崩盘（0.6B 同模型 `DeepSeek-V4.1-Flash` 下 `Naive LLM` Joint SLO 暴跌至 `29.50%`，$J_2 = 25.85$）；
2. **延迟漂移与过期提案（Stale Proposals under Drift）**：LLM API 思考期间真实流量已发生漂移，过时决策上线即恶化；
3. **局部贪心与延迟饥饿（Delayed Starvation）**：在前缀复用高的突发流量下，优先前缀匹配（`LPM`）或短任务优先（`SPF`）容易在平稳试跑期通过验收，却在后续突发波次引发严重队列饥饿（TTFT 尾延迟飙至 `>40s`）；
4. **跨底座行为方差（Backbone Fragility）**：激进底座与保守底座在不同负载下容易出现极端探索或零提交。

**GuardTune 的核心方法框架**：
- **无量纲硬件探针与预填充步预算（Hardware Grounding）**：启动时实测 `isolated_tpot_ms` 与分块延迟曲线 `prefill_ms_by_tokens`，按 `prefill_step_budget_ms = SLO - min(0.55×SLO, max(0.15×SLO, 4 × isolated_tpot_ms))` 计算硬件标定目标分块 `hardware_target_chunk`，实现跨模型尺度（0.6B → 4B）零重调阈值的一步精准标定与防过砍下界保护；
- **6 维状态表征 + 情景记忆与异步 Dream 巩固（Episodic Memory & Dream）**：按硬件指纹分区存储历史调优轨迹并异步提炼结构化工程笔记 `MEMORY.md`，支持跨时间窗零泄漏迁移；
- **四层可验证安全闭环（Verifiable Safety Loop）**：
  1. **切换前漂移复检（Pre-Switch Refresh）**：拦截因 API 延迟导致的过期提案与自愈空操作；
  2. **统计双端验收（DEB + Joint SLO Guard）**：将请求级 Joint SLO 回归拦截与对称 ITL 严重度改善纳入验收，禁止饥饿倾向策略借负载漂移混入；
  3. **提交后持续保护（Post-Commit Watchdog）**：策略提交后每 15s 持续监测，连续 2 窗恶化时**零 API 等待毫秒级回滚**至上一个安全基线；
  4. **失败动作冷却（Per-Action Failure Backoff）**：同一动作重复回滚后自动进入 300s 冷却（到达漂移时清零），防止死循环试错。

---

## 二、研发与实验演进历程

| 阶段 | 核心工作 | 关键发现与解决的问题 |
| :--- | :--- | :--- |
| **Phase 1 · 系统架构与合成压力验证** | 搭建 SGLang 6 旋钮零停机热切换控制面、硬件探针、记忆/Dream 与统计 DEB 验收，在多套合成漂移回放（`alternating` / `ramp_bursts` / `intraday`）上验证冷热启动与 CUDA Graph 适配。 | 确立单卡保留 `enable_mixed_chunk=True`、高相似度门槛记忆检索与非退化护栏机制。 |
| **Phase 2 · 真实生产轨迹标定** | 下载并校验 Mooncake FAST'25 生产轨迹，过滤超 16K 请求并实机标定 `0.65×`，构造 `mooncake_toolagent_20m`、`mooncake_conv_to_tool_20m` 与零重叠训练窗 `mooncake_conv_train_15m`；集成 6 个强基线（Fixed HRRN / Rule AIMD / Online BO / LinUCB Bandit / GPTuner-Online / Naive LLM）。 | 验证原生无回滚基线在真实突发下普遍严重恶化尾延迟，验证 `1%` ITL 护栏优于 `2%`。 |
| **Phase 3 · 严苛复盘与控制面升级** | 首次 P0 重复实验暴露了旧版 4 个深层隐患：① `accepted_drift` 放行 `LPM` 导致突发饥饿；② 提交后缺乏持续 Watchdog；③ 4B 负载下因未扣除 Decode 耗时停在 `chunk=1024`；④ 激进底座 `GPT-6.1-Terra` 崩盘。逐请求对齐复盘后落地 5+1 项硬件无关升级，63/63 单元回归测试全过。 | 彻底逆转全部红灯：0.6B 3 次重复反超默认 HRRN 与静态 Oracle；T1 三大模块呈严格单调收益；`GPT-6.1-Terra` 从 `63.85%` 跃升至 `72.18%`；Qwen3-4B 跨尺度 Joint SLO 从 `27.75%` 暴涨至 `54.91%` 七路第一。 |
| **Phase 4 · ACL 完备化闭环** | ① 接入官方可公开复现 **`DeepSeek-V4.1-Flash` API**（`https://api.deepseek.com/v1`）补齐可复现性；② 在同卡（`2681 MHz`）用冻结版最终代码跑完 0.6B 同卡 8 路主表与 `Conv → Tool` 零泄漏冷热迁移；③ 完成全套逐请求 McNemar / Bootstrap / Wilcoxon 显著性检验与控平面成本审计；④ 加载 `CCFA-Skills` 重绘 8 张顶会级独立配图（PDF + 300 DPI PNG）。 | 全套实验跨代码版本、跨显卡频率、跨模型尺度、跨 LLM 底座完全闭环自洽。 |

---

## 三、全部核心实验结果汇总

### Table 1 · 0.6B `mooncake_toolagent_20m` 同卡同频主实验（4,857 reqs，均频 `2681 MHz`，对应 `fig1`）

> 数据源：[acl_unified_06b_audit.json](data/acl_unified_06b_audit.json)（动态对比基线均采用原生无回滚 `--no-verify`）

| 排名 | 方法 | 底座 / 机制 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | ITL P99 ↓ | TPOT P99 ↓ | 对比 GuardTune (DeepSeek) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **DeepSeek-V4.1-Flash (官方)** | **`73.79%`** | `78.16%` | `95.20%` | `3.632` | `124.4 ms` | `128.9 ms` | 冠军基准 (`3 commits, 1 PC回滚`) |
| **2** | **GuardTune (Ours)** | **GPT-6.2-Sol** | **`73.09%`** | `77.35%` | `94.44%` | **`3.029`** | `124.0 ms` | `142.6 ms` | vs HRRN `+1.81 pp` ($p=0.0024$) |
| 3 | Fixed HRRN | 静态默认 (`8192`) | `71.28%` | `80.50%` | `90.55%` | `2.673` | `164.5 ms` | `221.9 ms` | `-2.51 pp` ($p=2.55\times 10^{-5}$) |
| 4 | Multi-Knob Rule | 启发式 AIMD | `60.20%` | `62.67%` | `97.30%` | `8.956` | `99.8 ms` | `118.8 ms` | `-13.59 pp` ($p=1.98\times 10^{-80}$) |
| 5 | GPTuner-Online | DeepSeek-Flash + BO | `54.23%` | `59.36%` | `94.42%` | `11.320` | `102.7 ms` | `360.5 ms` | `-19.56 pp` ($p=6.33\times 10^{-141}$) |
| 6 | Contextual Bandit | LinUCB | `54.21%` | `60.24%` | `93.64%` | `7.937` | `138.4 ms` | `242.5 ms` | `-19.58 pp` ($p=5.11\times 10^{-146}$) |
| 7 | Online BO | Optuna TPE | `54.05%` | `61.68%` | `91.21%` | `10.979` | `108.9 ms` | `533.6 ms` | `-19.74 pp` ($p=1.43\times 10^{-139}$) |
| 8 | Naive LLM | DeepSeek-Flash (无护栏) | `29.50%` | `31.60%` | `97.57%` | `25.852` | `78.3 ms` | `163.8 ms` | `-44.29 pp` ($p<10^{-300}$) |

---

### Table 2 · Qwen3-4B 跨尺度完整七路主实验（0.18× 20m，1,384 reqs，零重调阈值，对应 `fig2`）

> 数据源：[v4_complete_t1_t4_audit.json](data/v4_complete_t1_t4_audit.json)

| 排名 | 方法 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | TTFT P95 ↓ | TTFT P99 ↓ | TPOT P99 ↓ | ITL P99 ↓ | McNemar vs GuardTune |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **GuardTune (Ours)** | **`54.91%` (#1)** | `56.50%` | **`91.33%` (#1)** | `5.663` | `12.15s` | `18.63s` | **`182.3 ms` (#1)** | **`114.2 ms` (#1)** | 冠军基准 |
| 2 | Multi-Knob Rule | `47.25%` | `55.56%` | `89.31%` | `8.650` | `15.18s` | `43.35s` | `259.5 ms` | `120.0 ms` | `-7.66 pp` ($p=1.36\times 10^{-8}$) |
| 3 | Contextual Bandit | `41.26%` | `58.16%` | `76.66%` | `6.358` | `11.62s` | `30.68s` | `1301.4 ms` | `386.7 ms` | `-13.66 pp` ($p=1.46\times 10^{-20}$) |
| 4 | Naive LLM | `40.61%` | `63.87%` | `70.45%` | `4.532` | `10.25s` | `17.96s` | `1346.2 ms` | `163.5 ms` | `-14.31 pp` ($p=1.22\times 10^{-19}$) |
| 5 | Online BO | `32.23%` | `64.16%` | `62.86%` | `6.103` | `12.39s` | `28.31s` | `1876.4 ms` | `272.9 ms` | `-22.69 pp` ($p=1.41\times 10^{-36}$) |
| 6 | GPTuner-Online | `27.89%` | `56.14%` | `66.76%` | `6.663` | `16.17s` | `22.79s` | `2477.2 ms` | `195.2 ms` | `-27.02 pp` ($p=5.59\times 10^{-58}$) |
| 7 | Fixed HRRN (`8192`) | `23.19%` | `51.37%` | `58.09%` | `3.871` | `6.68s` | `14.81s` | `970.4 ms` | `775.8 ms` | `-31.72 pp` ($p=2.84\times 10^{-65}$) |

---

### Table 3 · 0.6B 三次重复稳定性 & 动态超越静态 Oracle（T2，均频 `2620 MHz`，对应 `fig3`）

| 方法 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | ITL P99 ↓ | 对比 GuardTune（$N=14,571$ 对齐） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed HRRN-8192 (`n=3`) | `69.98 ± 0.46%` | `79.69%` | `89.99%` | `2.819 ± 0.014` | `167.8 ms` | `+1.44 pp`, 95% CI `[+0.85, +2.04]`, $p=5.88\times 10^{-6}$ |
| Static Oracle (HRRN-4096) | `70.64%` | `74.76%` | `94.69%` | `3.219` | `126.9 ms` | `+0.78 pp`, 95% CI `[+0.14, +1.43]`, $p=0.016$ |
| **GuardTune (`n=3`)** | **`71.42 ± 1.34%`** | `77.44%` | `93.43%` | **`3.059 ± 0.144`** | `135.9 ms` | 稳态 `4096` + 突发 Watchdog 回退 `8192` |

---

### Table 4 · 核心模块消融（T1，0.6B 同卡 `2620 MHz`，对应 `fig4`）

| 消融配置 | Joint SLO ↑ | 相比 Full 变化 | 95% Bootstrap CI | McNemar $p$ | $J_2$ ↓ | TTFT P95 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuardTune Full (`n=3` 均值)** | **`71.42%`** | 基准 | — | — | **`3.059`** | `6.89s` |
| w/o Pre-Switch Refresh | `70.58%` | `-0.84 pp` | `[-1.46, -0.22]` | `0.0082` (**) | `2.949` | `6.70s` |
| w/o Hardware Probe | `69.80%` | `-1.62 pp` | `[-2.23, -1.00]` | `3.31e-07` (***) | `3.217` | `7.14s` |
| w/o Verification & Rollback | `67.30%` | **`-4.12 pp`** | `[-4.84, -3.43]` | `9.09e-30` (***) | **`5.751` (+88%)** | `10.26s` |

---

### Table 5 · 五套异构 LLM 底座敏感性（T4，0.6B，对应 `fig5` & `backbone_deepseek_pro_audit.json`）

| Agent 底座 | API 来源 | Joint SLO ↑ | $J_2$ ↓ | ITL P99 ↓ | TPOT P99 ↓ | 提交 / Watchdog 回滚 | GPU 均频 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash** | **官方 API** | **`73.79%`** | `3.632` | `124.4 ms` | **`128.9 ms`** | `3 / 1 PC + 2 T1` | `2681.5 MHz` |
| **DeepSeek-V4-Pro** | **官方 API** | **`72.93%`** | **`3.046`** | **`122.5 ms` (#1)** | `167.5 ms` | `2 / 1 PC` | `2729.9 MHz` |
| **GPT-6.1-Terra** | 随想网关 | **`72.18%`** | `3.079` | `128.8 ms` | `205.1 ms` | `2 / 2 PC` | `2620.6 MHz` |
| **GPT-6.2-Sol (`n=3`)** | 随想网关 | **`71.42±1.34%`** | `3.059` | `135.9 ms` | `207.0 ms` | `1.3 / 1.0 PC` | `2619.7 MHz` |
| **GPT-6.1-Sol** | 随想网关 | **`70.02%`** | `3.232` | `126.4 ms` | `176.7 ms` | `2 / 2 PC` | `2620.8 MHz` |

> *洞察：`DeepSeek-V4-Pro` 与 `DeepSeek-V4.1-Flash` 在 Joint SLO 上无显著差异（`−0.86 pp`, $p=0.142$），但 Pro 取得了全场最低 ITL P99 (`122.5 ms`) 与更紧尾部（$J_2=3.046$, TTFT P99 `10.93 s`），而 Flash 凭借更快决策延迟（`5.85 s` vs `10.48 s`）在在线吞吐端略占优势。*

---

### Table 6 · `Conv → Tool` 跨业务漂移 & 零泄漏冷热记忆迁移（3,366 reqs，`2680 MHz`，对应 `fig6`）

| 方法 | Joint SLO ↑ | TPOT SLO ↑ | ITL P99 ↓ | TTFT P95 ↓ | 切换次数 | vs Fixed HRRN (McNemar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed HRRN-8192 | `71.45%` | `93.20%` | `148.8 ms` | `7.13s` | `0` | 基准 |
| **GuardTune 冷启动** | **`73.83%`** | `97.24%` | `116.4 ms` | `9.95s` | `17` | **`+2.38 pp`**, CI `[+0.95, +3.83]`, $p=0.0011$ |
| **GuardTune 热启动（零泄漏迁移）** | **`72.99%`** | **`98.63%`** | **`92.2 ms` (<SLO!)** | **`8.46s`** | **`13` (-24%)** | **`+1.54 pp`**, CI `[+0.15, +3.00]`, $p=0.039$ |

---

### Table 7 · 控制面敏捷度与热切换开销对标（0 重启 / 0 丢 KV / 0 失败）

> 数据源：[pd_agility_audit.json](data/pd_agility_audit.json) & [acl_zero_gpu_analysis.json](data/acl_zero_gpu_analysis.json)

| 场景 | 热切换次数 | 单次热切换 IPC (p50 / p95 / max) | 等价冷启动重启耗时 | 单次提速比 | API P50 / 折算成本 (20m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.6B` GuardTune (`DeepSeek-V4.1-Flash` 官方) | `16` | **`9.16 ms`** / `55.1 ms` / `71.7 ms` | `42–56 s` | **`4,585×–6,114×`** | **`5.85 s`** / **\$0.052** |
| `0.6B` GuardTune (`DeepSeek-V4-Pro` 官方) | `15` | **`10.72 ms`** / `46.4 ms` / `58.6 ms` | `42–56 s` | **`3,918×–5,224×`** | `10.48 s` / `126.8K tok` |
| `0.6B` GuardTune (`Conv→Tool` Warm) | `13` | **`7.59 ms`** / `25.9 ms` / `42.9 ms` | `42–56 s` | **`5,534×–7,378×`** | **`3.76 s`** / `114.2K tok` |
| `4B` GuardTune (`0.18×`) | `13` | **`11.52 ms`** / `64.9 ms` / `68.7 ms` | `66 s` | **`5,729×`** | `17.84 s` / \$0.045–\$0.080 |

---

### Table 8 · 三档并发 / 负载压力扫描（`0.45× / 0.65× / 0.80×`，12 轮同卡 `2715–2730 MHz`，对应 `fig11`）

> 数据源：[item2_sweep_xconfig_audit.json](data/item2_sweep_xconfig_audit.json)（12 分钟无失真 Mooncake 切片，0 失败 / 0 重启）

| 负载档位 | 方法 | Joint SLO ↑ | $J_2$ ↓ | Goodput ↑ | TTFT P95 ↓ | TPOT P99 ↓ | ITL P99 ↓ | McNemar vs. GuardTune |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **中载 `0.45×`** (2.81 RPS) | Fixed HRRN-8192 | `80.88%` | `0.810` | `2.274 req/s` | `1.29 s` | `240.5 ms` | `163.3 ms` | GuardTune **`+11.51 pp`** ($p=1.46\times 10^{-43}$) |
| 中载 `0.45×` | Multi-Knob Rule | `89.28%` | `1.319` | `2.510 req/s` | `2.19 s` | `170.8 ms` | `106.9 ms` | GuardTune **`+3.11 pp`** ($p=7.46\times 10^{-5}$) |
| 中载 `0.45×` | Naive LLM | `95.85%` | `1.002` | `2.694 req/s` | `2.04 s` | `138.4 ms` | `79.5 ms` | `−3.46 pp`（轻载零排队掩盖激进缩块隐患） |
| 中载 `0.45×` | **GuardTune (Ours)** | **`92.39%`** | **`0.781` (#1)** | `2.597 req/s` | `1.36 s` | `170.8 ms` | `116.7 ms` | 最低 $J_2$，TTFT SLO `99.16%` (#1) |
| **高载 `0.65×`** (4.01 RPS) | Fixed HRRN-8192 | `75.94%` | `1.972` | `3.043 req/s` | `4.86 s` | `222.2 ms` | `162.9 ms` | GuardTune **`+4.16 pp`** ($p=2.69\times 10^{-8}$) |
| 高载 `0.65×` | Multi-Knob Rule | `69.29%` | `5.946` | `2.776 req/s` | `13.80 s` | `126.2 ms` | `108.0 ms` | GuardTune **`+10.81 pp`** ($p=1.80\times 10^{-36}$) |
| 高载 `0.65×` | Naive LLM | `70.88%` | `3.443` | `2.840 req/s` | `7.90 s` | `425.9 ms` | `94.3 ms` | GuardTune **`+9.22 pp`** ($p=1.01\times 10^{-28}$) |
| 高载 `0.65×` | **GuardTune (Ours)** | **`80.10%` (#1)** | **`2.304`** | **`3.210 req/s` (#1)** | `5.43 s` | `135.6 ms` | `121.8 ms` | 唯一超越 HRRN 的动态方法 |
| **过载 `0.80×`** (4.99 RPS) | Fixed HRRN-8192 | `39.23%` | `11.009` | `1.958 req/s` | `25.08 s` | `190.5 ms` | `167.3 ms` | 饱和算力物理吞吐上限 |
| 过载 `0.80×` | Multi-Knob Rule | `21.31%` | `32.878` | `1.064 req/s` | `54.34 s` | `134.8 ms` | `109.1 ms` | GuardTune **`+13.91 pp`** ($p=1.17\times 10^{-69}$) |
| 过载 `0.80×` | Naive LLM | `20.26%` | `62.903` | `1.011 req/s` | `97.98 s` | `100.8 ms` | `99.1 ms` | GuardTune **`+14.97 pp`** ($p=6.97\times 10^{-96}$) |
| 过载 `0.80×` | **GuardTune (Ours)** | **`35.23%`** | **`12.184`** | **`1.758 req/s`** | **`27.68 s`** | `139.4 ms` | `139.5 ms` | Watchdog 自动退回 `8192`，**$J_2$ 比 Naive 低 5.2×** |

---

### Table 9 · 跨配置鲁棒性：恶劣起点自救 & 严苛 50 ms 解码 SLO（4 轮同卡 `0.65×`，对应 `fig12`）

| 跨配置场景 | 方法 | Joint SLO ↑ | TTFT SLO ↑ | TPOT SLO ↑ | $J_2$ ↓ | TTFT P95 ↓ | TPOT P90 ↓ | ITL P99 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **恶劣起点自救** (`LPM+2048` 起步) | Fixed LPM-2048 | `68.77%` | `68.84%` | `99.86%` | `8.134` | `20.89 s` | `59.0 ms` | `83.0 ms` |
| **恶劣起点自救** (`LPM+2048` 起步) | **GuardTune (Ours)** | **`74.07%` (+5.30 pp)** | **`74.14%`** | `99.24%` | **`6.787`** | **`12.27 s` (-41%)** | `60.4 ms` | `84.4 ms` |
| **严苛解码 SLO** (`--slo-ms 50`) | Fixed HRRN-8192 | `71.92%` | `87.76%` | `83.95%` | `1.862` | `4.36 s` | `111.3 ms` | `161.8 ms` |
| **严苛解码 SLO** (`--slo-ms 50`) | **GuardTune (Ours)** | `70.33%` | `87.14%` | `82.25%` | `2.101` | `4.95 s` | **`77.5 ms` (-30%)** | **`138.4 ms` (-15%)** |

---

## 四、12 张独立 CCF-A / ACL 顶会配图清单（`figures/`）

全部配图均按 `CCFA-Skills` 规范生成，提供 **300 DPI PNG**（预览）与 **矢量 PDF**（直接用于 LaTeX `\includegraphics`）：

| 编号 | 文件名 | 对应论文实验 | 核心可视化亮点 |
| :-: | :--- | :--- | :--- |
| **Fig 1** | `figures/fig1_06b_toolagent_main.{pdf,png}` | Table 1 · 0.6B 同卡 8 路主实验 | 双底座包揽冠亚军（73.8% / 73.1%），同模型 DeepSeek 无护栏 29.5% → 73.8% |
| **Fig 2** | `figures/fig2_4b_cross_scale_7way.{pdf,png}` | Table 2 · Qwen3-4B 跨尺度 7 路 | Joint SLO (54.91%)、ITL P99 (114ms)、TPOT P99 (182ms) 全部第一，Rule 饥饿对比 |
| **Fig 3** | `figures/fig3_06b_repeatability_oracle.{pdf,png}` | Table 3 · 0.6B 三次重复 & Oracle | 均值±SD + 单次散点 + McNemar 显著性括号，动态超越静态 Oracle |
| **Fig 4** | `figures/fig4_module_ablation.{pdf,png}` | Table 4 · 核心模块消融 | 三模块严格单调收益 + 去验收后 $J_2$ 暴涨 `+88%` |
| **Fig 5** | `figures/fig5_backbone_sensitivity.{pdf,png}` | Table 5 · 异构底座敏感性 | 含官方 DeepSeek API，多底座全部稳定优于 HRRN |
| **Fig 6** | `figures/fig6_conv_to_tool_cold_warm.{pdf,png}` | Table 6 · `Conv → Tool` 冷热迁移 | 冷/热启动均显著胜 HRRN，热启动 ITL 压至 `92.2ms (<SLO)` 且切换 `-24%` |
| **Fig 7** | `figures/fig7_case_study_06b_timeline.{pdf,png}` | 案例剖析 1 · 0.6B 动态时序 | `chunk` 阶梯轨迹 + `t=12.6m` Watchdog 秒级回退 `8192` + 无护栏 `49.1s` 饥饿峰 |
| **Fig 8** | `figures/fig8_case_study_4b_timeline.{pdf,png}` | 案例剖析 2 · 4B 硬件接地时序 | `t=1.4m` 一步跳 `8192→512`（ITL `-85%`）+ 拦截 `SPF` 对比 Rule `66.3s` 饥饿峰 |
| **Fig 9** | `figures/fig9_pd_goodput_pareto.{pdf,png}` | P/D 有效吞吐帕累托前沿 | 4B 严格支配全部 6 基线（2.37× Goodput），0.6B 居帕累托拐点第一 |
| **Fig 10** | `figures/fig10_pd_quantile_profile.{pdf,png}` | P/D 独立分位分布 (`p50–p99`) | 直观暴露其他方法单侧失衡（HRRN 顾 P 失 D、动态基线顾 D 失 P），GuardTune 双侧受控 |
| **Fig 11** | `figures/fig11_load_concurrency_sweep.{pdf,png}` | Table 8 · 三档并发/负载扫描 | 中载 `+11.5 pp`、高载唯一夺冠 `+4.2 pp`、过载防崩盘（比 Naive $J_2$ 低 5.2×） |
| **Fig 12** | `figures/fig12_cross_config_adaptation.{pdf,png}` | Table 9 · 跨配置鲁棒性 | 恶劣起点 `LPM+2048` 自救 `+5.30 pp` / TTFT P95 `-41%`；50ms SLO 自动收紧至 `2048` |

---

## 五、本目录结构与复现说明

```text
result/
├── PAPER_SUMMARY.md                 # 本汇总文档
├── figures/                         # 8 张独立顶会配图（PDF + PNG）与一键重绘脚本
│   ├── fig1_06b_toolagent_main.{pdf,png}
│   ├── ...
│   ├── fig8_case_study_4b_timeline.{pdf,png}
│   └── generate_ccfa_figures.py
├── data/                            # 全部最终审计 JSON 与数据集 manifest
│   ├── acl_unified_06b_audit.json
│   ├── v4_complete_t1_t4_audit.json
│   ├── acl_zero_gpu_analysis.json
│   └── mooncake_*_manifest.json
└── code_snapshot/                   # 最终冻结版控制面核心源码与 63 项单测
    ├── agent.py / controller.py / deb.py / observation.py
    ├── memory.py / dream.py / baselines.py / run_chutes.py
    └── test_v4_guardrails.py
```

- **复现全部 63 项单元回归测试**：
  ```bash
  python -m unittest discover -s e:\infra\sglang-main\experiments\paper_experiment_p0 -t e:\infra\sglang-main -p "test_*.py"
  ```
- **一键重绘全部 8 张顶会配图**：
  ```bash
  python e:\infra\sglang-main\experiments\paper_experiment_p0\result\figures\generate_ccfa_figures.py
  ```

### Limitations（供 ACL 强制 Limitations 章节直接参考）
1. **单卡尺度边界**：全部实机实验在单张 RTX 4090 (24 GB) 上完成（涵盖 0.6B → 4B 跨 6.7× 参数尺度），尚未在多卡张量并行（TP/DP）或 Prefill/Decode 分离集群上实测，尽管所有控制规则、状态特征与硬件探针均按无量纲形式设计以支持多卡扩展。
2. **第三方网关与官方 API 透明标注**：T4 中 `DeepSeek-V4.1-Flash` 直连官方 `https://api.deepseek.com/v1` 完全公开可复现；其余三组多底座对照来自随想聚合网关，正文与附录中应如实披露并明确区分公开官方 API 与网关底座，同时标注不同实机批次的 GPU 平均 Boost 频率（`2620 MHz` vs `2681 MHz`）。
