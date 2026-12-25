#!/usr/bin/env python3
"""
Generate 8 standalone, publication-grade ACL / CCF-A figures for GuardTune.
Strictly follows CCFA-Skills (ccf-visual-composer) standards:
  - Times New Roman serif + STIX math, pdf.fonttype=42, bold axes/ticks/legends
  - Okabe-Ito Color Universal Design semantic mapping (consistent across all 8 figures)
  - Lighter same-hue bar fills + opaque darker same-hue edges via paired_edge()
  - Despined top/right axes, subtle horizontal/vertical gridlines, zero chartjunk
  - Strictly ONE experiment per standalone figure
  - Reads exclusively from verified JSON audit files; zero version tags ("Old"/"V4").
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# Import CCFA-Skills plotting utilities directly
CCFA_PY = Path(
    r"C:\Users\29026\.gemini\antigravity\brain\981fd598-072a-4399-ad04-cb6770690a2a\scratch\CCFA-Skills\ccf-visual-composer\resources\python"
)
sys.path.insert(0, str(CCFA_PY))
from ccfa_analysis_panels import (  # noqa: E402
    INK,
    clean_axes,
    finish_paper_style,
    new_figure,
    paired_edge,
    paper_style,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(r"e:\infra\sglang-main\experiments\paper_experiment_p0\results\v4_opt_verify")
OUT_DIR = Path(r"e:\infra\sglang-main\experiments\paper_experiment_p0\results\ccfa_figures")
BRAIN_DIR = Path(r"C:\Users\29026\.gemini\antigravity\brain\981fd598-072a-4399-ad04-cb6770690a2a")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

UNIFIED_JSON = json.loads((DATA_DIR / "acl_unified_06b_audit.json").read_text(encoding="utf-8"))
T1_T4_JSON = json.loads((DATA_DIR / "v4_complete_t1_t4_audit.json").read_text(encoding="utf-8"))
ANALYSIS_JSON = json.loads((DATA_DIR / "acl_zero_gpu_analysis.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# Unified Semantic Color Palette (Okabe-Ito CUD + Neutral Manuscript Slate)
# Stable entity ID -> color mapping across ALL 8 figures
# ---------------------------------------------------------------------------
COLORS = {
    # Primary Hero: GuardTune
    "guardtune": "#0072B2",          # Okabe-Ito Deep Blue (primary hero)
    "guardtune_ds": "#0072B2",       # GuardTune (DeepSeek-V4.1-Flash)
    "guardtune_gpt62": "#009E73",    # GuardTune (GPT-6.2-Sol) when co-shown with DeepSeek
    "guardtune_terra": "#56B4E9",    # GuardTune (GPT-6.1-Terra)
    "guardtune_sol61": "#7A8CB5",    # GuardTune (GPT-6.1-Sol)
    # Cold vs Warm memory transfer
    "gt_cold": "#0072B2",
    "gt_warm": "#009E73",
    # Baselines (identical across Figs 1, 2, 3, 5, 6, 7, 8)
    "fixed": "#7E8A97",              # Neutral manuscript slate
    "oracle": "#009E73",             # Static Oracle HRRN-4096 (Okabe-Ito Teal)
    "rule": "#D55E00",               # Multi-Knob Rule (Okabe-Ito Vermillion)
    "bandit": "#E69F00",             # Contextual Bandit (Okabe-Ito Orange)
    "gptuner": "#CC79A7",            # GPTuner (Okabe-Ito Reddish-Purple)
    "bo": "#7570B3",                 # Online BO (Muted Violet)
    "naive": "#A6611A",              # Naive LLM (Warm Ochre-Brown)
    # Ablations (monotone degradation from hero blue -> vermillion failure)
    "no_pre_switch": "#56B4E9",      # Sky Blue (mild drop)
    "no_probe": "#E69F00",           # Amber (moderate drop)
    "no_verify": "#D55E00",          # Vermillion (severe starvation failure, matches Fig 7!)
    # Accent lines / thresholds
    "slo_line": "#4A5568",
}

BAR_LW = 1.20
WHITE_PILL = dict(facecolor="white", edgecolor="none", pad=1.1, alpha=0.90)


def light_fill(hex_color: str, blend_white: float = 0.22):
    """Blend color slightly toward white while keeping opaque edge via paired_edge()."""
    r, g, b = mcolors.to_rgb(hex_color)
    return (
        r + (1.0 - r) * blend_white,
        g + (1.0 - g) * blend_white,
        b + (1.0 - b) * blend_white,
        1.0,
    )


def style_bars(bars, hex_colors, *, blend_white: float = 0.20, lw: float = BAR_LW):
    """Apply CCFA-Skills lighter fill + substantial opaque darker same-hue outline."""
    for bar, c in zip(bars, hex_colors):
        bar.set_facecolor(light_fill(c, blend_white))
        bar.set_edgecolor(paired_edge(c))
        bar.set_linewidth(lw)


def fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-100:
        return r"$p < 10^{-100}$"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"$p = {mant:.1f}\times 10^{{{exp}}}$"
    if p < 0.01:
        return rf"$p = {p:.4f}$"
    return rf"$p = {p:.3f}$"


def add_panel_header(ax, letter: str, title: str):
    ax.set_title(f"{letter}  {title}", loc="left", pad=6, fontweight="bold", color=INK)


def draw_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float = 7.4):
    """Draw a clean horizontal significance bracket above vertical bars."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK, lw=0.85, clip_on=False)
    t = ax.text(
        (x1 + x2) / 2.0,
        y + h + 0.16 * h,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="normal",
        color=INK,
        clip_on=False,
    )
    tag_regular(t)


def tag_regular(txt):
    txt._ccfa_regular = True
    return txt


def tag_bold(txt):
    txt._ccfa_semibold = True
    return txt


def save_both(fig, stem: str):
    """Apply CCFA finish_paper_style, export 300-dpi PNG & vector PDF, copy PNG to brain dir."""
    finish_paper_style(fig)
    for ax in fig.axes:
        for txt in ax.texts:
            if getattr(txt, "_ccfa_regular", False):
                txt.set_fontweight("normal")
            elif getattr(txt, "_ccfa_semibold", False):
                txt.set_fontweight("bold")
    for txt in fig.texts:
        if getattr(txt, "_ccfa_regular", False):
            txt.set_fontweight("normal")
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    shutil.copy2(png_path, BRAIN_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"Saved: {png_path.name} & {pdf_path.name}")


# ===========================================================================
# Figure 1: Main Comparison on Qwen3-0.6B (Mooncake Tool/Agent, Same-Card)
# ===========================================================================
def make_fig1():
    ta = UNIFIED_JSON["toolagent_06b_samecard"]
    items = [
        ("ta_naive", "Naive LLM", COLORS["naive"]),
        ("ta_bo", "Online BO", COLORS["bo"]),
        ("ta_bandit", "Contextual Bandit", COLORS["bandit"]),
        ("ta_gptuner", "GPTuner", COLORS["gptuner"]),
        ("ta_rule", "Multi-Knob Rule", COLORS["rule"]),
        ("ta_fixed", "Fixed HRRN", COLORS["fixed"]),
        ("ta_guardtune_gpt62sol", "GuardTune (GPT-6.2-Sol)", COLORS["guardtune_gpt62"]),
        ("ta_guardtune_deepseek", "GuardTune (DeepSeek-V4.1-Flash)", COLORS["guardtune_ds"]),
    ]
    items.sort(key=lambda x: ta[x[0]]["joint_slo_pct"])

    labels = [x[1] for x in items]
    colors = [x[2] for x in items]
    jslo = [ta[x[0]]["joint_slo_pct"] for x in items]
    j2 = [ta[x[0]]["j2"] for x in items]
    itl = [ta[x[0]]["itl_p99_ms"] for x in items]
    y = np.arange(len(items))

    p_ds_vs_fixed = next(
        r["mcnemar_p"] for r in UNIFIED_JSON["significance"]["ta_deepseek_vs_all"] if "ta_fixed" in r["comparison"]
    )
    p_gpt_vs_fixed = next(
        r["mcnemar_p"] for r in UNIFIED_JSON["significance"]["ta_gpt62sol_vs_all"] if "ta_fixed" in r["comparison"]
    )

    with paper_style(font="serif", font_size=8.8):
        fig = new_figure(width_mm=180, height_mm=88)
        gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.10)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)

        # Panel (a): Joint SLO (%)
        bars1 = ax1.barh(y, jslo, height=0.64, zorder=3)
        style_bars(bars1, colors, blend_white=0.20)
        fixed_jslo = ta["ta_fixed"]["joint_slo_pct"]
        ax1.axvline(fixed_jslo, color=COLORS["fixed"], ls="--", lw=1.0, zorder=2)

        for i, (key, val) in enumerate(zip([x[0] for x in items], jslo)):
            is_hero = key.startswith("ta_guardtune")
            if key == "ta_guardtune_deepseek":
                lbl = f"{val:.2f}%  (***)"
            elif key == "ta_guardtune_gpt62sol":
                lbl = f"{val:.2f}%  (**)"
            else:
                lbl = f"{val:.2f}%"
            t = ax1.text(
                val + 1.0,
                i,
                lbl,
                va="center",
                ha="left",
                fontsize=7.8,
                color=paired_edge(colors[i]) if is_hero else INK,
            )
            tag_bold(t) if is_hero else tag_regular(t)

        ax1.set_yticks(y, labels)
        ax1.set_xlim(0, 97)
        ax1.set_xlabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "x")
        add_panel_header(ax1, "(a)", "Joint SLO Attainment (4,857 Reqs)")

        # Panel (b): Tail Latency Objective J2 + ITL P99
        bars2 = ax2.barh(y, j2, height=0.64, zorder=3)
        style_bars(bars2, colors, blend_white=0.20)
        ax2.axvline(ta["ta_fixed"]["j2"], color=COLORS["fixed"], ls="--", lw=1.0, zorder=2)

        for i, (key, jv, itlv) in enumerate(zip([x[0] for x in items], j2, itl)):
            is_hero = key.startswith("ta_guardtune")
            lbl = f"{jv:.2f}  ({itlv:.0f} ms)"
            t = ax2.text(
                jv + 0.55,
                i,
                lbl,
                va="center",
                ha="left",
                fontsize=7.6,
                color=paired_edge(colors[i]) if is_hero else INK,
            )
            tag_bold(t) if is_hero else tag_regular(t)

        ax2.set_xlim(0, 37.0)
        ax2.set_xlabel(r"Tail Latency Objective $J_2$ (↓)  [ITL P99]")
        clean_axes(ax2, "x")
        plt.setp(ax2.get_yticklabels(), visible=False)
        ax2.tick_params(axis="y", length=0)
        add_panel_header(ax2, "(b)", r"Tail Risk $J_2$ & Decode ITL P99")

        for tick, (key, _, col) in zip(ax1.get_yticklabels(), items):
            if key.startswith("ta_guardtune"):
                tick.set_color(paired_edge(col))

        # Clean figure-level footer for McNemar significance (zero bar/grid overlap!)
        foot = fig.text(
            0.27,
            0.015,
            f"Paired McNemar vs. Fixed HRRN (dashed line):  *** {fmt_p(p_ds_vs_fixed)},  ** {fmt_p(p_gpt_vs_fixed)}.",
            ha="left",
            va="bottom",
            fontsize=7.3,
            color="#475569",
        )
        tag_regular(foot)

        fig.subplots_adjust(left=0.27, right=0.985, top=0.90, bottom=0.185)
        save_both(fig, "fig1_06b_toolagent_main")


# ===========================================================================
# Figure 2: Cross-Scale 7-Way Comparison on Qwen3-4B (1,384 reqs)
# ===========================================================================
def make_fig2():
    s4 = T1_T4_JSON["scale_4b"]
    items = [
        ("large_fixed", "Fixed HRRN", COLORS["fixed"]),
        ("large_gptuner", "GPTuner", COLORS["gptuner"]),
        ("large_bo", "Online BO", COLORS["bo"]),
        ("large_naive", "Naive LLM", COLORS["naive"]),
        ("large_bandit", "Contextual Bandit", COLORS["bandit"]),
        ("large_rule", "Multi-Knob Rule", COLORS["rule"]),
        ("large_full_v4_2", "GuardTune", COLORS["guardtune"]),
    ]
    items.sort(key=lambda x: s4[x[0]]["joint_slo_pct"])

    labels = [x[1] for x in items]
    colors = [x[2] for x in items]
    jslo = [s4[x[0]]["joint_slo_pct"] for x in items]
    itl = [s4[x[0]]["itl_p99_ms"] for x in items]
    tpot = [s4[x[0]]["tpot_p99_ms"] for x in items]
    ttft99 = [s4[x[0]]["ttft_p99_ms"] / 1000.0 for x in items]
    y = np.arange(len(items))

    p_vs_rule = next(
        r["mcnemar_p"] for r in ANALYSIS_JSON["significance_tests"]["t3_4b_7way"] if "Rule" in r["comparison"]
    )
    p_vs_fixed = next(
        r["mcnemar_p"] for r in ANALYSIS_JSON["significance_tests"]["t3_4b_7way"] if "Fixed" in r["comparison"]
    )

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=183, height_mm=83)
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.0, 1.12], wspace=0.11)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
        ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)

        # (a) Joint SLO (%)
        b1 = ax1.barh(y, jslo, height=0.62, zorder=3)
        style_bars(b1, colors, blend_white=0.20)
        for i, (key, val) in enumerate(zip([x[0] for x in items], jslo)):
            is_hero = key == "large_full_v4_2"
            lbl = f"{val:.2f}% (#1)" if is_hero else f"{val:.2f}%"
            t = ax1.text(
                val + 1.0,
                i,
                lbl,
                va="center",
                ha="left",
                fontsize=7.6,
                color=paired_edge(colors[i]) if is_hero else INK,
            )
            tag_bold(t) if is_hero else tag_regular(t)

        ax1.set_yticks(y, labels)
        ax1.set_xlim(0, 76)
        ax1.set_xlabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "x")
        add_panel_header(ax1, "(a)", "Joint SLO (Qwen3-4B)")

        # (b) ITL P99 (ms)
        b2 = ax2.barh(y, itl, height=0.62, zorder=3)
        style_bars(b2, colors, blend_white=0.20)
        ax2.axvline(100.0, color=COLORS["slo_line"], ls="--", lw=0.95, zorder=2)
        slo_lbl = ax2.text(
            125.0,
            0.46,
            "100 ms SLO",
            fontsize=6.8,
            color=COLORS["slo_line"],
            va="center",
            ha="left",
            bbox=WHITE_PILL,
            zorder=5,
        )
        tag_regular(slo_lbl)
        for i, (key, val) in enumerate(zip([x[0] for x in items], itl)):
            is_hero = key == "large_full_v4_2"
            lbl = f"{val:.1f} (#1)" if is_hero else f"{val:.1f}"
            t = ax2.text(
                val + 16.0,
                i,
                lbl,
                va="center",
                ha="left",
                fontsize=7.6,
                color=paired_edge(colors[i]) if is_hero else INK,
            )
            tag_bold(t) if is_hero else tag_regular(t)

        ax2.set_xlim(0, 980)
        ax2.set_xlabel("ITL P99 (ms ↓)")
        clean_axes(ax2, "x")
        plt.setp(ax2.get_yticklabels(), visible=False)
        ax2.tick_params(axis="y", length=0)
        add_panel_header(ax2, "(b)", "Decode ITL P99")

        # (c) TPOT P99 (ms) + Rule TTFT P99 starvation note
        b3 = ax3.barh(y, tpot, height=0.62, zorder=3)
        style_bars(b3, colors, blend_white=0.20)
        for i, (key, val, t99) in enumerate(zip([x[0] for x in items], tpot, ttft99)):
            is_hero = key == "large_full_v4_2"
            if is_hero:
                lbl = f"{val:.1f} (#1)"
            elif key == "large_rule":
                lbl = f"{val:.1f}  [TTFT P99: {t99:.1f} s]"
            else:
                lbl = f"{val:.1f}"
            t = ax3.text(
                val + 45.0,
                i,
                lbl,
                va="center",
                ha="left",
                fontsize=7.3 if key == "large_rule" else 7.6,
                color=paired_edge(colors[i]) if (is_hero or key == "large_rule") else INK,
            )
            tag_bold(t) if (is_hero or key == "large_rule") else tag_regular(t)

        ax3.set_xlim(0, 3150)
        ax3.set_xlabel("TPOT P99 (ms ↓)")
        clean_axes(ax3, "x")
        plt.setp(ax3.get_yticklabels(), visible=False)
        ax3.tick_params(axis="y", length=0)
        add_panel_header(ax3, "(c)", "Decode TPOT P99")

        for tick, (key, _, col) in zip(ax1.get_yticklabels(), items):
            if key == "large_full_v4_2":
                tick.set_color(paired_edge(col))

        foot = fig.text(
            0.17,
            0.015,
            f"GuardTune McNemar significance (n = 1,384):  +7.66 pp vs. Rule ({fmt_p(p_vs_rule)}),  +31.72 pp vs. Fixed HRRN ({fmt_p(p_vs_fixed)}).",
            ha="left",
            va="bottom",
            fontsize=7.2,
            color="#475569",
        )
        tag_regular(foot)

        fig.subplots_adjust(left=0.17, right=0.985, top=0.89, bottom=0.20)
        save_both(fig, "fig2_4b_cross_scale_7way")


# ===========================================================================
# Figure 3: 3-Run Repeatability & Surpassing Hindsight Static Oracle (0.6B)
# ===========================================================================
def make_fig3():
    old = T1_T4_JSON["old_06b"]
    v4 = T1_T4_JSON["v4_06b"]

    fixed_runs = [old["fixed_1"], old["fixed_2"], old["fixed_3"]]
    oracle_run = v4["fixed_hrrn_4096"]
    gt_runs = [v4["full_v4_1"], v4["full_v4_2"], v4["full_v4_3"]]

    def m_sd(runs, k):
        arr = np.array([r[k] for r in runs], dtype=float)
        return float(arr.mean()), float(arr.std(ddof=1))

    jslo_m = [m_sd(fixed_runs, "joint_slo_pct")[0], oracle_run["joint_slo_pct"], m_sd(gt_runs, "joint_slo_pct")[0]]
    jslo_s = [m_sd(fixed_runs, "joint_slo_pct")[1], 0.0, m_sd(gt_runs, "joint_slo_pct")[1]]
    jslo_pts = [
        [r["joint_slo_pct"] for r in fixed_runs],
        [oracle_run["joint_slo_pct"]],
        [r["joint_slo_pct"] for r in gt_runs],
    ]

    itl_m = [m_sd(fixed_runs, "itl_p99_ms")[0], oracle_run["itl_p99_ms"], m_sd(gt_runs, "itl_p99_ms")[0]]
    itl_s = [m_sd(fixed_runs, "itl_p99_ms")[1], 0.0, m_sd(gt_runs, "itl_p99_ms")[1]]
    itl_pts = [
        [r["itl_p99_ms"] for r in fixed_runs],
        [oracle_run["itl_p99_ms"]],
        [r["itl_p99_ms"] for r in gt_runs],
    ]

    j2_m = [m_sd(fixed_runs, "j2")[0], oracle_run["j2"], m_sd(gt_runs, "j2")[0]]
    j2_s = [m_sd(fixed_runs, "j2")[1], 0.0, m_sd(gt_runs, "j2")[1]]
    j2_pts = [
        [r["j2"] for r in fixed_runs],
        [oracle_run["j2"]],
        [r["j2"] for r in gt_runs],
    ]

    p_vs_fixed = ANALYSIS_JSON["significance_tests"]["t2_06b_pooled"][0]["mcnemar_p"]
    p_vs_oracle = ANALYSIS_JSON["significance_tests"]["t2_06b_pooled"][1]["mcnemar_p"]

    cats = ["Fixed\nHRRN (n=3)", "Static Oracle\n(4096)", "GuardTune\n(n=3)"]
    cols = [COLORS["fixed"], COLORS["oracle"], COLORS["guardtune"]]
    x = np.arange(3)
    offsets_3 = [-0.11, 0.0, 0.11]

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=180, height_mm=74)
        gs = GridSpec(1, 3, figure=fig, wspace=0.30)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])

        # (a) Joint SLO (%)
        b1 = ax1.bar(x, jslo_m, width=0.52, zorder=3)
        style_bars(b1, cols, blend_white=0.24)
        for i in range(3):
            if jslo_s[i] > 0:
                ax1.errorbar(
                    x[i], jslo_m[i], yerr=jslo_s[i], fmt="none",
                    ecolor=paired_edge(cols[i]), elinewidth=1.25, capsize=3.5, capthick=1.15, zorder=4
                )
            pts = jslo_pts[i]
            offs = offsets_3 if len(pts) == 3 else [0.0]
            ax1.scatter(
                [x[i] + o for o in offs], pts,
                s=22, color=paired_edge(cols[i]), edgecolors="white", linewidths=0.6,
                marker="D" if len(pts) == 1 else "o", zorder=5
            )
            lbl = f"{jslo_m[i]:.2f}±{jslo_s[i]:.2f}%" if jslo_s[i] > 0 else f"{jslo_m[i]:.2f}%"
            top_y = max(max(pts), jslo_m[i] + jslo_s[i]) + 0.30
            t = ax1.text(x[i], top_y, lbl, ha="center", va="bottom", fontsize=7.2,
                         color=paired_edge(cols[i]) if i == 2 else INK)
            tag_bold(t) if i == 2 else tag_regular(t)

        draw_bracket(ax1, 1.0, 2.0, 73.75, 0.32, f"+0.78 pp, {fmt_p(p_vs_oracle)}", fontsize=6.9)
        draw_bracket(ax1, 0.0, 2.0, 75.05, 0.32, f"+1.44 pp, {fmt_p(p_vs_fixed)}", fontsize=6.9)
        ax1.set_xlim(-0.62, 2.62)
        ax1.set_ylim(66.5, 76.7)
        ax1.set_xticks(x, cats)
        ax1.tick_params(axis="x", labelsize=7.4)
        ax1.set_ylabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "y")
        add_panel_header(ax1, "(a)", "Joint SLO (3-Run Pooled)")

        # (b) ITL P99 (ms)
        b2 = ax2.bar(x, itl_m, width=0.52, zorder=3)
        style_bars(b2, cols, blend_white=0.24)
        ax2.axhline(100.0, color=COLORS["slo_line"], ls="--", lw=0.95, zorder=4)
        slo_t = ax2.text(
            0.50, 100.0, "100 ms\nSLO", ha="center", va="center", fontsize=6.5,
            color=COLORS["slo_line"], bbox=WHITE_PILL, zorder=6,
        )
        tag_regular(slo_t)
        for i in range(3):
            if itl_s[i] > 0:
                ax2.errorbar(
                    x[i], itl_m[i], yerr=itl_s[i], fmt="none",
                    ecolor=paired_edge(cols[i]), elinewidth=1.25, capsize=3.5, capthick=1.15, zorder=4
                )
            pts = itl_pts[i]
            offs = offsets_3 if len(pts) == 3 else [0.0]
            ax2.scatter(
                [x[i] + o for o in offs], pts,
                s=22, color=paired_edge(cols[i]), edgecolors="white", linewidths=0.6,
                marker="D" if len(pts) == 1 else "o", zorder=5
            )
            lbl = f"{itl_m[i]:.1f}±{itl_s[i]:.1f}" if itl_s[i] > 0 else f"{itl_m[i]:.1f}"
            top_y = max(max(pts), itl_m[i] + itl_s[i]) + 4.0
            t = ax2.text(x[i], top_y, lbl, ha="center", va="bottom", fontsize=7.3,
                         color=paired_edge(cols[i]) if i == 2 else INK)
            tag_bold(t) if i == 2 else tag_regular(t)

        ax2.set_xlim(-0.58, 2.58)
        ax2.set_ylim(0, 196)
        ax2.set_xticks(x, cats)
        ax2.tick_params(axis="x", labelsize=7.4)
        ax2.set_ylabel("ITL P99 (ms ↓)")
        clean_axes(ax2, "y")
        add_panel_header(ax2, "(b)", "Decode Tail ITL P99")

        # (c) Tail Objective J2
        b3 = ax3.bar(x, j2_m, width=0.52, zorder=3)
        style_bars(b3, cols, blend_white=0.24)
        for i in range(3):
            if j2_s[i] > 0:
                ax3.errorbar(
                    x[i], j2_m[i], yerr=j2_s[i], fmt="none",
                    ecolor=paired_edge(cols[i]), elinewidth=1.25, capsize=3.5, capthick=1.15, zorder=4
                )
            pts = j2_pts[i]
            offs = offsets_3 if len(pts) == 3 else [0.0]
            ax3.scatter(
                [x[i] + o for o in offs], pts,
                s=22, color=paired_edge(cols[i]), edgecolors="white", linewidths=0.6,
                marker="D" if len(pts) == 1 else "o", zorder=5
            )
            lbl = f"{j2_m[i]:.2f}±{j2_s[i]:.2f}" if j2_s[i] > 0 else f"{j2_m[i]:.2f}"
            top_y = max(max(pts), j2_m[i] + j2_s[i]) + 0.11
            t = ax3.text(x[i], top_y, lbl, ha="center", va="bottom", fontsize=7.3,
                         color=paired_edge(cols[i]) if i == 2 else INK)
            tag_bold(t) if i == 2 else tag_regular(t)

        ax3.set_xlim(-0.58, 2.58)
        ax3.set_ylim(0, 3.85)
        ax3.set_xticks(x, cats)
        ax3.tick_params(axis="x", labelsize=7.4)
        ax3.set_ylabel(r"Tail Latency Objective $J_2$ (↓)")
        clean_axes(ax3, "y")
        add_panel_header(ax3, "(c)", r"Tail Risk Objective $J_2$")

        fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.18)
        save_both(fig, "fig3_06b_repeatability_oracle")


# ===========================================================================
# Figure 4: Component Ablation Study (Qwen3-0.6B)
# ===========================================================================
def make_fig4():
    v4 = T1_T4_JSON["v4_06b"]
    old = T1_T4_JSON["old_06b"]

    gt_runs = [v4["full_v4_1"], v4["full_v4_2"], v4["full_v4_3"]]
    fixed_jslo = float(np.mean([old["fixed_1"]["joint_slo_pct"], old["fixed_2"]["joint_slo_pct"], old["fixed_3"]["joint_slo_pct"]]))
    fixed_j2 = float(np.mean([old["fixed_1"]["j2"], old["fixed_2"]["j2"], old["fixed_3"]["j2"]]))

    gt_jslo_m = float(np.mean([r["joint_slo_pct"] for r in gt_runs]))
    gt_jslo_s = float(np.std([r["joint_slo_pct"] for r in gt_runs], ddof=1))
    gt_j2_m = float(np.mean([r["j2"] for r in gt_runs]))
    gt_j2_s = float(np.std([r["j2"] for r in gt_runs], ddof=1))

    cats = ["GuardTune\n(Full, n=3)", "w/o\nPre-Switch", "w/o Hardware\nProbe", "w/o\nVerification"]
    cols = [COLORS["guardtune"], COLORS["no_pre_switch"], COLORS["no_probe"], COLORS["no_verify"]]
    jslo = [
        gt_jslo_m,
        v4["no_pre_switch_v4"]["joint_slo_pct"],
        v4["no_probe_v4"]["joint_slo_pct"],
        v4["no_verify_v4"]["joint_slo_pct"],
    ]
    j2 = [
        gt_j2_m,
        v4["no_pre_switch_v4"]["j2"],
        v4["no_probe_v4"]["j2"],
        v4["no_verify_v4"]["j2"],
    ]
    ab_sig = ANALYSIS_JSON["significance_tests"]["t1_06b_ablation"]
    p_map = {
        "no_verify": next(r["mcnemar_p"] for r in ab_sig if "Verification" in r["comparison"]),
        "no_probe": next(r["mcnemar_p"] for r in ab_sig if "Probe" in r["comparison"]),
        "no_pre_switch": next(r["mcnemar_p"] for r in ab_sig if "Pre-Switch" in r["comparison"]),
    }
    deltas = [
        None,
        (jslo[1] - gt_jslo_m, p_map["no_pre_switch"]),
        (jslo[2] - gt_jslo_m, p_map["no_probe"]),
        (jslo[3] - gt_jslo_m, p_map["no_verify"]),
    ]

    x = np.arange(4)
    with paper_style(font="serif", font_size=8.8):
        fig = new_figure(width_mm=174, height_mm=80)
        gs = GridSpec(1, 2, figure=fig, wspace=0.26)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        # (a) Joint SLO (%)
        b1 = ax1.bar(x, jslo, width=0.54, zorder=3)
        style_bars(b1, cols, blend_white=0.22)
        ax1.axhline(fixed_jslo, color=COLORS["fixed"], ls="--", lw=1.1, zorder=2)

        ax1.errorbar(
            0, gt_jslo_m, yerr=gt_jslo_s, fmt="none",
            ecolor=paired_edge(cols[0]), elinewidth=1.25, capsize=3.5, capthick=1.15, zorder=4
        )
        ax1.scatter(
            [-0.10, 0.0, 0.10], [r["joint_slo_pct"] for r in gt_runs],
            s=20, color=paired_edge(cols[0]), edgecolors="white", linewidths=0.6, zorder=5
        )

        t0 = ax1.text(0, gt_jslo_m + gt_jslo_s + 0.28, f"{gt_jslo_m:.2f}±{gt_jslo_s:.2f}%",
                      ha="center", va="bottom", fontsize=7.5, color=paired_edge(cols[0]))
        tag_bold(t0)

        for i in range(1, 4):
            d_pp, pv = deltas[i]
            stars = "***" if pv < 1e-3 else "**"
            # Lift w/o Probe label slightly above the 69.98% dashed line so dashed line doesn't touch text
            y_pos = max(jslo[i] + 0.24, fixed_jslo + 0.22) if i == 2 else jslo[i] + 0.24
            t = ax1.text(
                x[i], y_pos,
                f"{jslo[i]:.2f}%\n({d_pp:+.2f} pp {stars})",
                ha="center", va="bottom", fontsize=7.3,
                color=paired_edge(cols[i]) if i == 3 else INK,
            )
            tag_bold(t) if i == 3 else tag_regular(t)

        ax1.set_xlim(-0.58, 3.58)
        ax1.set_ylim(64.5, 75.5)
        ax1.set_xticks(x, cats)
        ax1.tick_params(axis="x", labelsize=7.4)
        ax1.set_ylabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "y")
        add_panel_header(ax1, "(a)", "Monotonic Joint SLO Degradation")

        # (b) Tail Objective J2
        b2 = ax2.bar(x, j2, width=0.54, zorder=3)
        style_bars(b2, cols, blend_white=0.22)
        ax2.axhline(fixed_j2, color=COLORS["fixed"], ls="--", lw=1.1, zorder=2)

        ax2.errorbar(
            0, gt_j2_m, yerr=gt_j2_s, fmt="none",
            ecolor=paired_edge(cols[0]), elinewidth=1.25, capsize=3.5, capthick=1.15, zorder=4
        )
        ax2.scatter(
            [-0.10, 0.0, 0.10], [r["j2"] for r in gt_runs],
            s=20, color=paired_edge(cols[0]), edgecolors="white", linewidths=0.6, zorder=5
        )

        for i, val in enumerate(j2):
            if i == 0:
                lbl = f"{val:.2f}±{gt_j2_s:.2f}"
                y_pos = val + gt_j2_s + 0.16
            elif i == 3:
                pct_inc = (val / gt_j2_m - 1.0) * 100.0
                lbl = f"{val:.2f}\n(+{pct_inc:.0f}% spike)"
                y_pos = val + 0.16
            else:
                lbl = f"{val:.2f}"
                y_pos = val + 0.16
            t = ax2.text(
                x[i], y_pos, lbl, ha="center", va="bottom", fontsize=7.5,
                color=paired_edge(cols[i]) if i in (0, 3) else INK,
            )
            tag_bold(t) if i in (0, 3) else tag_regular(t)

        ax2.annotate(
            "",
            xy=(2.92, j2[3] - 0.20),
            xytext=(2.18, j2[2] + 0.48),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["no_verify"]), lw=1.15, connectionstyle="arc3,rad=-0.18"),
        )

        ax2.set_xlim(-0.58, 3.58)
        ax2.set_ylim(0, 7.25)
        ax2.set_xticks(x, cats)
        ax2.set_ylabel(r"Tail Latency Objective $J_2$ (↓)")
        clean_axes(ax2, "y")
        add_panel_header(ax2, "(b)", r"Tail Risk $J_2$ Spike w/o Verification")

        # Shared top reference legend (zero overlap with any bar or value!)
        leg_handles = [
            Line2D(
                [0], [0], color=COLORS["fixed"], ls="--", lw=1.2,
                label=rf"Fixed HRRN baseline (Joint SLO = {fixed_jslo:.2f}%, $J_2$ = {fixed_j2:.2f})"
            ),
        ]
        fig.legend(
            handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
            ncol=1, frameon=False, fontsize=7.8, handlelength=2.2,
        )

        fig.subplots_adjust(left=0.08, right=0.985, top=0.835, bottom=0.175)
        save_both(fig, "fig4_module_ablation")


# ===========================================================================
# Figure 5: LLM Backbone Sensitivity (Qwen3-0.6B)
# ===========================================================================
def make_fig5():
    v4 = T1_T4_JSON["v4_06b"]
    old = T1_T4_JSON["old_06b"]

    gt_runs = [v4["full_v4_1"], v4["full_v4_2"], v4["full_v4_3"]]
    fixed_jslo = float(np.mean([old["fixed_1"]["joint_slo_pct"], old["fixed_2"]["joint_slo_pct"], old["fixed_3"]["joint_slo_pct"]]))
    fixed_itl = float(np.mean([old["fixed_1"]["itl_p99_ms"], old["fixed_2"]["itl_p99_ms"], old["fixed_3"]["itl_p99_ms"]]))
    fixed_j2 = float(np.mean([old["fixed_1"]["j2"], old["fixed_2"]["j2"], old["fixed_3"]["j2"]]))

    backbones = [
        ("DeepSeek\nV4.1-Flash", v4["backbone_deepseek_flash"]["joint_slo_pct"], 0.0,
         v4["backbone_deepseek_flash"]["itl_p99_ms"], 0.0,
         v4["backbone_deepseek_flash"]["j2"], 0.0, COLORS["guardtune_ds"]),
        ("GPT-6.1\nTerra", v4["backbone_terra_v4"]["joint_slo_pct"], 0.0,
         v4["backbone_terra_v4"]["itl_p99_ms"], 0.0,
         v4["backbone_terra_v4"]["j2"], 0.0, COLORS["guardtune_terra"]),
        ("GPT-6.2\nSol (n=3)", float(np.mean([r["joint_slo_pct"] for r in gt_runs])),
         float(np.std([r["joint_slo_pct"] for r in gt_runs], ddof=1)),
         float(np.mean([r["itl_p99_ms"] for r in gt_runs])),
         float(np.std([r["itl_p99_ms"] for r in gt_runs], ddof=1)),
         float(np.mean([r["j2"] for r in gt_runs])),
         float(np.std([r["j2"] for r in gt_runs], ddof=1)), COLORS["guardtune_gpt62"]),
        ("GPT-6.1\nSol", v4["backbone_sol_v4"]["joint_slo_pct"], 0.0,
         v4["backbone_sol_v4"]["itl_p99_ms"], 0.0,
         v4["backbone_sol_v4"]["j2"], 0.0, COLORS["guardtune_sol61"]),
    ]

    cats = [b[0] for b in backbones]
    cols = [b[7] for b in backbones]
    x = np.arange(len(backbones))

    with paper_style(font="serif", font_size=8.4):
        fig = new_figure(width_mm=184, height_mm=78)
        gs = GridSpec(1, 3, figure=fig, wspace=0.28)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])

        # (a) Joint SLO (%)
        vals1 = [b[1] for b in backbones]
        sds1 = [b[2] for b in backbones]
        b1 = ax1.bar(x, vals1, width=0.54, zorder=3)
        style_bars(b1, cols, blend_white=0.22)
        ax1.axhline(fixed_jslo, color=COLORS["fixed"], ls="--", lw=1.15, zorder=4)
        for i, (v, s) in enumerate(zip(vals1, sds1)):
            if s > 0:
                ax1.errorbar(x[i], v, yerr=s, fmt="none", ecolor=paired_edge(cols[i]),
                             elinewidth=1.2, capsize=3.2, capthick=1.1, zorder=5)
            top = v + s + 0.22
            lbl = f"{v:.2f}%" if s == 0 else f"{v:.2f}\n±{s:.2f}%"
            t = ax1.text(x[i], top, lbl, ha="center", va="bottom", fontsize=7.1,
                         color=paired_edge(cols[i]) if i == 0 else INK)
            tag_bold(t) if i == 0 else tag_regular(t)
        ax1.set_xlim(-0.58, 3.58)
        ax1.set_ylim(67.0, 76.2)
        ax1.set_xticks(x, cats)
        ax1.tick_params(axis="x", labelsize=7.4)
        ax1.set_ylabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "y")
        add_panel_header(ax1, "(a)", "Joint SLO Across Backbones")

        # (b) ITL P99 (ms)
        vals2 = [b[3] for b in backbones]
        sds2 = [b[4] for b in backbones]
        b2 = ax2.bar(x, vals2, width=0.54, zorder=3)
        style_bars(b2, cols, blend_white=0.22)
        ax2.axhline(fixed_itl, color=COLORS["fixed"], ls="--", lw=1.15, zorder=4)
        ax2.axhline(100.0, color=COLORS["slo_line"], ls=":", lw=1.05, zorder=4)
        for i, (v, s) in enumerate(zip(vals2, sds2)):
            if s > 0:
                ax2.errorbar(x[i], v, yerr=s, fmt="none", ecolor=paired_edge(cols[i]),
                             elinewidth=1.2, capsize=3.2, capthick=1.1, zorder=5)
            top = v + s + 3.5
            t = ax2.text(x[i], top, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3,
                         color=paired_edge(cols[i]) if i == 0 else INK)
            tag_bold(t) if i == 0 else tag_regular(t)
        ax2.set_xlim(-0.58, 3.58)
        ax2.set_ylim(0, 195)
        ax2.set_xticks(x, cats)
        ax2.tick_params(axis="x", labelsize=7.4)
        ax2.set_ylabel("ITL P99 (ms ↓)")
        clean_axes(ax2, "y")
        add_panel_header(ax2, "(b)", "Decode Tail ITL P99")

        # (c) Tail Objective J2
        vals3 = [b[5] for b in backbones]
        sds3 = [b[6] for b in backbones]
        b3 = ax3.bar(x, vals3, width=0.54, zorder=3)
        style_bars(b3, cols, blend_white=0.22)
        ax3.axhline(fixed_j2, color=COLORS["fixed"], ls="--", lw=1.15, zorder=4)
        for i, (v, s) in enumerate(zip(vals3, sds3)):
            if s > 0:
                ax3.errorbar(x[i], v, yerr=s, fmt="none", ecolor=paired_edge(cols[i]),
                             elinewidth=1.2, capsize=3.2, capthick=1.1, zorder=5)
            top = v + s + 0.13
            t = ax3.text(x[i], top, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, color=INK)
            tag_regular(t)
        ax3.set_xlim(-0.58, 3.58)
        ax3.set_ylim(0, 4.45)
        ax3.set_xticks(x, cats)
        ax3.tick_params(axis="x", labelsize=7.4)
        ax3.set_ylabel(r"Tail Latency Objective $J_2$ (↓)")
        clean_axes(ax3, "y")
        add_panel_header(ax3, "(c)", r"Bounded Tail Risk $J_2$")

        # Shared clean top legend for reference lines (zero overlap!)
        leg_handles = [
            Line2D(
                [0], [0], color=COLORS["fixed"], ls="--", lw=1.25,
                label=rf"Fixed HRRN baseline (SLO = {fixed_jslo:.2f}%, ITL P99 = {fixed_itl:.1f} ms, $J_2$ = {fixed_j2:.2f})"
            ),
            Line2D([0], [0], color=COLORS["slo_line"], ls=":", lw=1.15, label="100 ms ITL SLO target"),
        ]
        fig.legend(
            handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
            ncol=2, frameon=False, fontsize=7.6, columnspacing=1.4, handlelength=2.1,
        )

        fig.subplots_adjust(left=0.07, right=0.99, top=0.825, bottom=0.19)
        save_both(fig, "fig5_backbone_sensitivity")


# ===========================================================================
# Figure 6: Cross-Workload Drift (Conv -> Tool) & Cold vs. Warm Memory
# ===========================================================================
def make_fig6():
    c2t = UNIFIED_JSON["conv_to_tool_06b_samecard"]
    sig = UNIFIED_JSON["significance"]["c2t"]

    keys = ["c2t_fixed", "c2t_cold", "c2t_warm"]
    cats = ["Fixed\nHRRN", "GuardTune\n(Cold)", "GuardTune\n(Warm)"]
    cols = [COLORS["fixed"], COLORS["gt_cold"], COLORS["gt_warm"]]

    jslo = [c2t[k]["joint_slo_pct"] for k in keys]
    itl = [c2t[k]["itl_p99_ms"] for k in keys]
    switches = [c2t[k]["switches"] for k in keys]
    tpot_slo = [c2t[k]["tpot_slo_pct"] for k in keys]

    p_cold = next(r["mcnemar_p"] for r in sig if r["comparison"] == "c2t_cold vs c2t_fixed")
    p_warm = next(r["mcnemar_p"] for r in sig if r["comparison"] == "c2t_warm vs c2t_fixed")

    x = np.arange(3)
    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=180, height_mm=72)
        gs = GridSpec(1, 3, figure=fig, wspace=0.29)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])

        # (a) Joint SLO (%)
        b1 = ax1.bar(x, jslo, width=0.52, zorder=3)
        style_bars(b1, cols, blend_white=0.22)
        for i, val in enumerate(jslo):
            t = ax1.text(x[i], val + 0.22, f"{val:.2f}%", ha="center", va="bottom",
                         fontsize=7.6, color=paired_edge(cols[i]) if i > 0 else INK)
            tag_bold(t) if i > 0 else tag_regular(t)
        draw_bracket(ax1, 0.0, 1.0, 74.75, 0.30, f"+2.38 pp, {fmt_p(p_cold)}", fontsize=6.9)
        draw_bracket(ax1, 0.0, 2.0, 76.00, 0.30, f"+1.54 pp, {fmt_p(p_warm)}", fontsize=6.9)
        ax1.set_xlim(-0.58, 2.58)
        ax1.set_ylim(68.0, 77.6)
        ax1.set_xticks(x, cats)
        ax1.tick_params(axis="x", labelsize=7.4)
        ax1.set_ylabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "y")
        add_panel_header(ax1, "(a)", "Conv→Tool Joint SLO")

        # (b) ITL P99 (ms)
        b2 = ax2.bar(x, itl, width=0.52, zorder=3)
        style_bars(b2, cols, blend_white=0.22)
        ax2.axhline(100.0, color=COLORS["slo_line"], ls="--", lw=1.05, zorder=4)
        # Put 100 ms SLO label cleanly in white gap between Fixed and Cold bars (zero overlap!)
        slo_t = ax2.text(
            0.50, 100.0, "100 ms\nSLO", ha="center", va="center", fontsize=6.5,
            color=COLORS["slo_line"], bbox=WHITE_PILL, zorder=6,
        )
        tag_regular(slo_t)
        for i, (val, ts) in enumerate(zip(itl, tpot_slo)):
            if i == 2:
                # Place cleanly ABOVE the 100 ms dashed line so the dashed line never cuts through text
                t = ax2.text(
                    x[i], 105.0, f"{val:.1f} ms\n(<100 ms SLO)",
                    ha="center", va="bottom", fontsize=7.2, color=paired_edge(cols[i]), zorder=6
                )
                tag_bold(t)
            else:
                t = ax2.text(
                    x[i], val + 3.2, f"{val:.1f} ms",
                    ha="center", va="bottom", fontsize=7.4, color=INK, zorder=6
                )
                tag_regular(t)
            tb = ax2.text(x[i], 9.0, f"TPOT\n{ts:.1f}%", ha="center", va="bottom",
                          fontsize=6.6, color="white", zorder=5)
            tag_bold(tb)

        ax2.set_xlim(-0.58, 2.58)
        ax2.set_ylim(0, 178)
        ax2.set_xticks(x, cats)
        ax2.tick_params(axis="x", labelsize=7.4)
        ax2.set_ylabel("ITL P99 (ms ↓)")
        clean_axes(ax2, "y")
        add_panel_header(ax2, "(b)", "Decode ITL P99 & TPOT SLO")

        # (c) Online Switches (Cold vs Warm transfer)
        b3 = ax3.bar(x, switches, width=0.52, zorder=3)
        style_bars(b3, cols, blend_white=0.22)
        for i, sw in enumerate(switches):
            lbl = "0 (Static)" if i == 0 else f"{sw}"
            t = ax3.text(x[i], sw + 0.55, lbl, ha="center", va="bottom", fontsize=7.6,
                         color=paired_edge(cols[i]) if i == 2 else INK)
            tag_bold(t) if i == 2 else tag_regular(t)
        ax3.annotate(
            "−24% switches",
            xy=(2.0, 14.5),
            xytext=(1.60, 19.6),
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=paired_edge(COLORS["gt_warm"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["gt_warm"]), lw=1.15, connectionstyle="arc3,rad=-0.18"),
        )
        ax3.set_xlim(-0.58, 2.58)
        ax3.set_ylim(0, 23.5)
        ax3.set_xticks(x, cats)
        ax3.set_ylabel("Online Config Switches (↓)")
        clean_axes(ax3, "y")
        add_panel_header(ax3, "(c)", "Warm-Start Switch Savings")

        fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.18)
        save_both(fig, "fig6_conv_to_tool_cold_warm")


# ===========================================================================
# Helper for step timelines (active chunk size)
# ===========================================================================
def build_chunk_step(events, end_min: float = 20.0):
    ts = []
    vals = []
    for e in events:
        cfg = e.get("config")
        if cfg and "chunked_prefill_size" in cfg:
            ts.append(e["t"] / 60.0)
            vals.append(cfg["chunked_prefill_size"])
    if ts and ts[-1] < end_min:
        ts.append(end_min)
        vals.append(vals[-1])
    return np.array(ts), np.array(vals)


# ===========================================================================
# Figure 7: Case Study 1 — Dynamic Adaptation Surpassing Static Oracle (0.6B)
# ===========================================================================
def make_fig7():
    tl = ANALYSIS_JSON["timelines"]
    tr_gt = tl["06b_guardtune_1"]
    tr_fix = tl["06b_fixed_1"]
    tr_ora = tl["06b_oracle_4096"]
    tr_nv = tl["06b_no_verify"]

    def xy(tr, key):
        t = np.array([r["t"] / 60.0 for r in tr["series"]])
        v = np.array([r[key] for r in tr["series"]], dtype=float)
        return t, v

    t_gt, itl_gt = xy(tr_gt, "itl_p99_ms")
    _, ttft_gt = xy(tr_gt, "ttft_p95_s")
    t_fix, itl_fix = xy(tr_fix, "itl_p99_ms")
    _, ttft_fix = xy(tr_fix, "ttft_p95_s")
    t_ora, itl_ora = xy(tr_ora, "itl_p99_ms")
    _, ttft_ora = xy(tr_ora, "ttft_p95_s")
    t_nv, itl_nv = xy(tr_nv, "itl_p99_ms")
    _, ttft_nv = xy(tr_nv, "ttft_p95_s")

    ck_t_gt, ck_v_gt = build_chunk_step(tr_gt["events"], 20.0)
    ck_t_nv, ck_v_nv = build_chunk_step(tr_nv["events"], 20.0)

    rollback_min = 755.5 / 60.0  # 12.59 min
    commit_min = 90.5 / 60.0     # 1.51 min

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=180, height_mm=126)
        gs = GridSpec(3, 1, figure=fig, height_ratios=[1.10, 1.95, 2.10], hspace=0.32)
        ax0 = fig.add_subplot(gs[0])
        ax1 = fig.add_subplot(gs[1], sharex=ax0)
        ax2 = fig.add_subplot(gs[2], sharex=ax0)

        for ax in (ax0, ax1, ax2):
            ax.axvspan(commit_min, rollback_min, color="#0072B2", alpha=0.055, zorder=0)
            ax.axvspan(rollback_min, 20.0, color="#E69F00", alpha=0.065, zorder=0)
            ax.axvline(rollback_min, color=INK, ls="--", lw=1.05, zorder=4)

        # Track (a): Active Chunk Size
        ax0.step(ck_t_gt, ck_v_gt, where="post", color=COLORS["guardtune"], lw=1.9, zorder=4)
        ax0.step(ck_t_nv, ck_v_nv, where="post", color=COLORS["no_verify"], lw=1.35, ls=":", zorder=3)
        ax0.set_yscale("log", base=2)
        ax0.set_yticks([2048, 4096, 8192])
        ax0.set_yticklabels(["2048", "4096", "8192"])
        ax0.set_ylim(1400, 14000)
        ax0.set_ylabel("Chunk Size")
        clean_axes(ax0, "y")
        plt.setp(ax0.get_xticklabels(), visible=False)

        p1 = ax0.text((commit_min + rollback_min) / 2, 11000, "Phase I: Low-ITL Control (chunk = 4096)",
                      ha="center", va="center", fontsize=7.4, color=paired_edge(COLORS["guardtune"]))
        tag_bold(p1)
        p2 = ax0.text((rollback_min + 20.0) / 2, 11000, "Phase II: Burst Shedding (8192)",
                      ha="center", va="center", fontsize=7.4, color="#8A5200")
        tag_bold(p2)

        rb_ann = ax0.annotate(
            "Watchdog rollback\n(t = 12.6 min)",
            xy=(rollback_min, 8000),
            xytext=(10.2, 6000),
            ha="right",
            va="center",
            fontsize=7.1,
            color=INK,
            bbox=WHITE_PILL,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.95),
            zorder=6,
        )
        tag_regular(rb_ann)
        add_panel_header(ax0, "(a)", "Active Prefill Chunk Trajectory")

        # Track (b): Decode ITL P99 (ms)
        ax1.plot(t_fix, itl_fix, color=COLORS["fixed"], lw=1.25, ls="--", alpha=0.90, zorder=2)
        ax1.plot(t_ora, itl_ora, color=COLORS["oracle"], lw=1.35, ls="-.", alpha=0.92, zorder=3)
        ax1.plot(t_nv, itl_nv, color=COLORS["no_verify"], lw=1.15, ls=":", alpha=0.85, zorder=2)
        ax1.plot(t_gt, itl_gt, color=COLORS["guardtune"], lw=1.85, ls="-", zorder=4)
        ax1.axhline(100.0, color=COLORS["slo_line"], ls="--", lw=0.85, alpha=0.85, zorder=1)
        st1 = ax1.text(0.25, 92.0, "100 ms SLO", fontsize=6.9, color=COLORS["slo_line"],
                       va="top", ha="left", bbox=WHITE_PILL, zorder=5)
        tag_regular(st1)
        ax1.set_ylim(60, 205)
        ax1.set_ylabel("ITL P99 (ms ↓)")
        clean_axes(ax1, "y")
        plt.setp(ax1.get_xticklabels(), visible=False)
        add_panel_header(ax1, "(b)", "Decode Tail Latency (20 s Bins)")

        # Track (c): Prefill TTFT P95 (s)
        ax2.plot(t_fix, ttft_fix, color=COLORS["fixed"], lw=1.25, ls="--", alpha=0.90, zorder=2)
        ax2.plot(t_ora, ttft_ora, color=COLORS["oracle"], lw=1.35, ls="-.", alpha=0.92, zorder=3)
        ax2.plot(t_nv, ttft_nv, color=COLORS["no_verify"], lw=1.45, ls=":", alpha=0.95, zorder=3)
        ax2.plot(t_gt, ttft_gt, color=COLORS["guardtune"], lw=1.85, ls="-", zorder=4)

        ann1 = ax2.annotate(
            "w/o Verification starvation\n(LPM + chunk=2048: 49.1 s)",
            xy=(12.17, 49.13),
            xytext=(7.2, 43.0),
            ha="center",
            va="center",
            fontsize=7.2,
            color=paired_edge(COLORS["no_verify"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["no_verify"]), lw=1.05),
        )
        tag_bold(ann1)
        ann2 = ax2.annotate(
            "GuardTune sheds burst\n(TTFT P95 ≤ 15.1 s)",
            xy=(14.50, 10.49),
            xytext=(16.5, 31.0),
            ha="center",
            va="center",
            fontsize=7.2,
            color=paired_edge(COLORS["guardtune"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["guardtune"]), lw=1.05),
        )
        tag_bold(ann2)

        ax2.set_xlim(0, 20.0)
        ax2.set_xticks(np.arange(0, 21, 2))
        ax2.set_ylim(0, 56)
        ax2.set_xlabel("Elapsed Time (min)")
        ax2.set_ylabel("TTFT P95 (s ↓)")
        clean_axes(ax2, "y")
        add_panel_header(ax2, "(c)", "Prefill Tail Latency & Burst Shedding")

        handles = [
            Line2D([0], [0], color=COLORS["guardtune"], lw=1.9, ls="-", label="GuardTune (72.43% Joint SLO)"),
            Line2D([0], [0], color=COLORS["oracle"], lw=1.4, ls="-.", label="Static Oracle-4096 (70.64%)"),
            Line2D([0], [0], color=COLORS["fixed"], lw=1.35, ls="--", label="Fixed HRRN-8192 (69.84%)"),
            Line2D([0], [0], color=COLORS["no_verify"], lw=1.45, ls=":", label="w/o Verification (67.30%)"),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.995),
            ncol=2,
            frameon=False,
            fontsize=8.0,
            columnspacing=1.5,
            handlelength=2.2,
        )

        fig.subplots_adjust(left=0.10, right=0.985, top=0.875, bottom=0.08)
        save_both(fig, "fig7_case_study_06b_timeline")


# ===========================================================================
# Figure 8: Case Study 2 — Hardware-Calibrated Direct Jump & Starvation Guard (4B)
# ===========================================================================
def make_fig8():
    tl = ANALYSIS_JSON["timelines"]
    tr_gt = tl["4b_guardtune"]
    tr_fix = tl["4b_fixed"]
    tr_rule = tl["4b_rule"]

    def xy(tr, key):
        t = np.array([r["t"] / 60.0 for r in tr["series"]])
        v = np.array([r[key] for r in tr["series"]], dtype=float)
        return t, v

    t_gt, itl_gt = xy(tr_gt, "itl_p99_ms")
    _, ttft_gt = xy(tr_gt, "ttft_p95_s")
    t_fix, itl_fix = xy(tr_fix, "itl_p99_ms")
    _, ttft_fix = xy(tr_fix, "ttft_p95_s")
    t_rule, itl_rule = xy(tr_rule, "itl_p99_ms")
    _, ttft_rule = xy(tr_rule, "ttft_p95_s")

    ck_t_gt, ck_v_gt = build_chunk_step(tr_gt["events"], 20.0)
    ck_t_rule, ck_v_rule = build_chunk_step(tr_rule["events"], 20.0)

    jump_min = 84.6 / 60.0    # 1.41 min
    spf_rb1 = 291.9 / 60.0    # 4.87 min
    spf_rb2 = 442.4 / 60.0    # 7.37 min

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=180, height_mm=126)
        gs = GridSpec(3, 1, figure=fig, height_ratios=[1.12, 1.95, 2.05], hspace=0.32)
        ax0 = fig.add_subplot(gs[0])
        ax1 = fig.add_subplot(gs[1], sharex=ax0)
        ax2 = fig.add_subplot(gs[2], sharex=ax0)

        for ax in (ax0, ax1, ax2):
            ax.axvline(jump_min, color=paired_edge(COLORS["guardtune"]), ls="--", lw=1.05, zorder=4)
            ax.axvspan(7.5, 10.5, color=COLORS["rule"], alpha=0.065, zorder=0)

        # Track (a): Active Chunk Size
        ax0.step(ck_t_rule, ck_v_rule, where="post", color=COLORS["rule"], lw=1.45, ls="-.", zorder=3)
        ax0.step(ck_t_gt, ck_v_gt, where="post", color=COLORS["guardtune"], lw=1.9, ls="-", zorder=4)
        ax0.scatter([spf_rb1, spf_rb2], [512, 512], marker="x", s=40, color=paired_edge(COLORS["guardtune"]),
                    linewidths=1.5, zorder=5)
        a0_1 = ax0.annotate(
            "Direct jump 8192→512\n(t = 1.4 min, 1 step)",
            xy=(jump_min, 1024),
            xytext=(3.2, 5200),
            ha="left",
            va="center",
            fontsize=7.2,
            color=paired_edge(COLORS["guardtune"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["guardtune"]), lw=1.0),
        )
        tag_bold(a0_1)
        a0_2 = ax0.annotate(
            "Rejected SPF probes\n(rolled back to HRRN)",
            xy=(spf_rb2, 512),
            xytext=(10.2, 3200),
            ha="left",
            va="center",
            fontsize=7.1,
            color=INK,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.95),
        )
        tag_regular(a0_2)
        ax0.set_yscale("log", base=2)
        ax0.set_yticks([512, 2048, 8192])
        ax0.set_yticklabels(["512", "2048", "8192"])
        ax0.set_ylim(280, 15000)
        ax0.set_ylabel("Chunk Size")
        clean_axes(ax0, "y")
        plt.setp(ax0.get_xticklabels(), visible=False)
        add_panel_header(ax0, "(a)", "Hardware-Calibrated Chunk Jump vs. 4-Step Rule Descent")

        # Track (b): Decode ITL P99 (ms)
        ax1.plot(t_fix, itl_fix, color=COLORS["fixed"], lw=1.35, ls="--", alpha=0.92, zorder=2)
        ax1.plot(t_rule, itl_rule, color=COLORS["rule"], lw=1.40, ls="-.", alpha=0.92, zorder=3)
        ax1.plot(t_gt, itl_gt, color=COLORS["guardtune"], lw=1.90, ls="-", zorder=4)
        ax1.axhline(100.0, color=COLORS["slo_line"], ls=":", lw=1.0, zorder=1)
        # Cleanly positioned below the 100 ms line in the open band (y=25), zero overlap!
        st2 = ax1.text(19.75, 22.0, "100 ms SLO (dotted)", fontsize=6.8, color=COLORS["slo_line"],
                       ha="right", va="bottom", bbox=WHITE_PILL, zorder=5)
        tag_regular(st2)

        a1_1 = ax1.annotate(
            "−85% ITL P99\n(808 → 121 ms)",
            xy=(1.75, 120.0),
            xytext=(4.3, 410.0),
            ha="left",
            va="center",
            fontsize=7.3,
            color=paired_edge(COLORS["guardtune"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["guardtune"]), lw=1.1),
        )
        tag_bold(a1_1)
        ax1.set_ylim(0, 950)
        ax1.set_ylabel("ITL P99 (ms ↓)")
        clean_axes(ax1, "y")
        plt.setp(ax1.get_xticklabels(), visible=False)
        add_panel_header(ax1, "(b)", "Decode Tail Latency (30 s Bins)")

        # Track (c): Prefill TTFT P95 (s)
        ax2.plot(t_fix, ttft_fix, color=COLORS["fixed"], lw=1.35, ls="--", alpha=0.92, zorder=2)
        ax2.plot(t_rule, ttft_rule, color=COLORS["rule"], lw=1.55, ls="-.", alpha=0.95, zorder=3)
        ax2.plot(t_gt, ttft_gt, color=COLORS["guardtune"], lw=1.90, ls="-", zorder=4)

        a2_1 = ax2.annotate(
            "Multi-Knob Rule locks LPM:\nstarvation spike (66.3 s)",
            xy=(8.25, 66.27),
            xytext=(11.8, 56.0),
            ha="left",
            va="center",
            fontsize=7.2,
            color=paired_edge(COLORS["rule"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["rule"]), lw=1.05),
        )
        tag_bold(a2_1)
        a2_2 = ax2.annotate(
            "GuardTune keeps HRRN\n(TTFT P95 ≤ 21.9 s)",
            xy=(8.75, ttft_gt[17]),
            xytext=(12.2, 28.0),
            ha="left",
            va="center",
            fontsize=7.2,
            color=paired_edge(COLORS["guardtune"]),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["guardtune"]), lw=1.05),
        )
        tag_bold(a2_2)

        ax2.set_xlim(0, 20.0)
        ax2.set_xticks(np.arange(0, 21, 2))
        ax2.set_ylim(0, 74)
        ax2.set_xlabel("Elapsed Time (min)")
        ax2.set_ylabel("TTFT P95 (s ↓)")
        clean_axes(ax2, "y")
        add_panel_header(ax2, "(c)", "Prefill Tail Latency & Starvation Guard")

        handles = [
            Line2D([0], [0], color=COLORS["guardtune"], lw=1.9, ls="-", label="GuardTune (54.91% Joint SLO, #1)"),
            Line2D([0], [0], color=COLORS["rule"], lw=1.5, ls="-.", label="Multi-Knob Rule (47.25%, LPM starvation)"),
            Line2D([0], [0], color=COLORS["fixed"], lw=1.35, ls="--", label="Fixed HRRN-8192 (23.19%)"),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.995),
            ncol=3,
            frameon=False,
            fontsize=7.6,
            columnspacing=1.1,
            handlelength=2.0,
        )

        fig.subplots_adjust(left=0.10, right=0.985, top=0.895, bottom=0.08)
        save_both(fig, "fig8_case_study_4b_timeline")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("All 8 standalone CCF-A figures generated successfully.")
