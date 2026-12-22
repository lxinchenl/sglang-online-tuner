# `paper_experiment` — 论文实验统一底座与强基线矩阵

本目录从最新版 [final](../final) 完整复制（已包含 `retract_relief`、`max_dist=1.75 / k=2` 相似度门槛、`MEMORY.md` 瘦身、`Dream` `still_breached` 归因修正），并在 [baselines.py](baselines.py) 中接入了 4 类论文级在线强基线，所有基线与主方法共享同一套 SGLang 6 旋钮空间、同一引擎实例、同一 30s 试跑与指标口径。

## 参考论文仓库（`references/`）
- `references/GPTuner`：`SolidLao/GPTuner`（VLDB 2024 / SIGMOD'24 Research Highlight）—— 离线 LLM 知识剪枝 + Coarse-to-Fine BO 范式参考。
- `references/auto-tuning-vllm`：`InseeFrLab/auto-tuning-vllm` —— Optuna-TPE 面向 LLM 推理引擎的超参自动调优参考。

## 全部 8 种可对比模式（`--agent-mode`）

| `--agent-mode` | 方法类别 | 核心机制 | 论文对比定位 |
| :--- | :--- | :--- | :--- |
| `fixed` | 静态基线 | 固定配置（FCFS / HRRN / SGLang 默认 LPM / Sarathi-style 小 chunk / Best Static Oracle） | 静态下界 & 单配置上限 |
| `rule` | 规则反馈控制 | [multi_knob_rule.py](multi_knob_rule.py) 手工阈值多旋钮启发式 | 传统规则控制器基线 |
| `bo` | 黑盒贝叶斯优化 | `OnlineBOAgent`：滑动窗口（默认 24）Optuna-TPE（multivariate） | 传统黑盒优化（测样本效率） |
| `bandit` | 非平稳上下文老虎机 | `DiscountedLinUCBAgent`：指数遗忘因子 $\gamma=0.85$ + 36 维 `(W_6d, E) × action` 联合特征 LinUCB | 非平稳在线学习强基线 |
| `gptuner` | 顶会 LLM+BO 范式 | `GPTunerOnlineAgent`：启动 1 次 LLM 知识剪枝 + 3 个热起点 + Coarse-to-Fine Optuna-TPE（0 在线 LLM 调用） | 对标 VLDB'24 GPTuner 范式 |
| `naive_llm` | 零样本裸 LLM 消融 | `NaiveLLMAgent`：自动关闭 `startup_probe`、领域规则、Watchdog、`pre_switch_refresh` 与 Memory/Dream | 剥离系统设计的纯 LLM 消融基线 |
| `gpt` (Cold) | 本文方法（冷启动） | 完整 `startup_probe` + 因果规则 + Watchdog + DEB + `pre_switch_refresh` | 本文主方法（冷启动） |
| `gpt` (Warm) | 本文方法（热启动） | 冷启动 + 相似度门槛（`max_dist=1.75, k=2`）+ 瘦身 `MEMORY.md` + Auto-Dream | 本文主方法（跨轮/跨 Trace 记忆演进） |

## 常用运行命令示例

```bash
# 1) Online BO (Optuna-TPE)
python -u -m experiments.paper_experiment.run_chutes \
  --trace <stream.jsonl> --root <out/bo> --url http://127.0.0.1:30103 \
  --agent-mode bo --bo-window 24 --baseline-seed 42 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions --kv-capacity 65536 --slo-ms 100 --duration 1200

# 2) Non-Stationary Discounted LinUCB
python -u -m experiments.paper_experiment.run_chutes \
  --trace <stream.jsonl> --root <out/bandit> --url http://127.0.0.1:30103 \
  --agent-mode bandit --bandit-gamma 0.85 --bandit-alpha 0.65 --baseline-seed 42 \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions --kv-capacity 65536 --slo-ms 100 --duration 1200

# 3) GPTuner-Online (1-shot LLM Pruning + Coarse-to-Fine BO)
python -u -m experiments.paper_experiment.run_chutes \
  --trace <stream.jsonl> --root <out/gptuner> --url http://127.0.0.1:30103 \
  --agent-mode gptuner --model gpt-6.2-sol --gptuner-coarse-budget 6 --probe-mixed \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions --kv-capacity 65536 --slo-ms 100 --duration 1200

# 4) Naive LLM (Zero-shot bare LLM ablation; add `--no-verify` to disable DEB/Watchdog rollback)
python -u -m experiments.paper_experiment.run_chutes \
  --trace <stream.jsonl> --root <out/naive_llm> --url http://127.0.0.1:30103 \
  --agent-mode naive_llm --model gpt-6.2-sol --no-verify \
  --initial-policy hrrn --initial-chunk 8192 --auto-actions --kv-capacity 65536 --slo-ms 100 --duration 1200
```

> **回滚开关说明**：默认开启 DEB + Watchdog 试跑验证与自动回滚；任意基线（`rule` / `bo` / `bandit` / `gptuner` / `naive_llm`）加上 `--no-verify` 后均切换为无回滚开环直接生效（`DirectApply`），方便做“有/无本文验证门禁”对照。
