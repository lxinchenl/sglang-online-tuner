#!/usr/bin/env python3
"""
Generate standalone CCF-A / ACL figures for Item 2:
  - fig11_load_concurrency_sweep.{pdf,png}: Joint SLO & Tail Risk J2 across 0.45x / 0.65x / 0.80x load tiers
  - fig12_cross_config_adaptation.{pdf,png}: Adverse Start Self-Healing (LPM-2048) & Tight 50ms SLO Adaptation
"""
from __future__ import annotations

import json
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

DATA_DIR = Path(r"e:\infra\sglang-main\experiments\paper_experiment_p0\results\v4_opt_verify")
OUT_DIR = Path(r"e:\infra\sglang-main\experiments\paper_experiment_p0\results\ccfa_figures")
BRAIN_DIR = Path(r"C:\Users\29026\.gemini\antigravity\brain\981fd598-072a-4399-ad04-cb6770690a2a")
D = json.loads((DATA_DIR / "item2_sweep_xconfig_audit.json").read_text(encoding="utf-8"))

COLORS = {
    "guardtune": "#0072B2",
    "fixed": "#7E8A97",
    "rule": "#D55E00",
    "naive": "#A6611A",
}

WHITE_PILL = dict(facecolor="white", edgecolor="none", pad=0.9, alpha=0.88)


def light_fill(hex_color: str, blend_white: float = 0.22):
    r, g, b = mcolors.to_rgb(hex_color)
    return (
        r + (1.0 - r) * blend_white,
        g + (1.0 - g) * blend_white,
        b + (1.0 - b) * blend_white,
        1.0,
    )


def style_bars(bars, hex_colors, *, blend_white: float = 0.22, lw: float = 1.2):
    for bar, c in zip(bars, hex_colors):
        bar.set_facecolor(light_fill(c, blend_white))
        bar.set_edgecolor(paired_edge(c))
        bar.set_linewidth(lw)


def tag_bold(t):
    t._ccfa_preserve_weight = True
    t.set_fontweight("bold")
    return t


def tag_regular(t):
    t._ccfa_preserve_weight = True
    t.set_fontweight("normal")
    return t


def save_both(fig, stem: str):
    finish_paper_style(fig)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    shutil.copy2(png_path, BRAIN_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def make_fig11_load_sweep():
    runs = D["runs"]
    tiers = ["045", "065", "080"]
    x = np.array([0, 1, 2], dtype=float)
    x_labels = [
        "Moderate (0.45×)\n2.81 RPS",
        "High Load (0.65×)\n4.01 RPS",
        "Overload (0.80×)\n4.99 RPS",
    ]

    methods = [
        ("guardtune", "GuardTune (Ours)", COLORS["guardtune"], "o", "-", 2.3, 6.8),
        ("fixed", "Fixed HRRN-8192", COLORS["fixed"], "s", "--", 1.8, 5.8),
        ("rule", "Multi-Knob Rule", COLORS["rule"], "^", "-.", 1.7, 6.0),
        ("naive", "Naive LLM", COLORS["naive"], "X", ":", 1.8, 6.4),
    ]

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=183, height_mm=84)
        gs = GridSpec(1, 2, figure=fig, wspace=0.26)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        # ---- Panel (a): Joint SLO (%) vs Load Tier ----
        for key, label, col, mk, ls, lw, ms in methods:
            ys = [runs[f"sweep_{t}_{key}"]["joint_slo_pct"] for t in tiers]
            z = 6 if key == "guardtune" else 4
            ax1.plot(
                x, ys, color=col, marker=mk, linestyle=ls, linewidth=lw,
                markersize=ms, markeredgecolor="white", markeredgewidth=0.65,
                label=label, zorder=z,
            )

        # Clean annotations at each load tier (zero overlap)
        ann_a = [
            # Moderate (x=0)
            (0, runs["sweep_045_naive"]["joint_slo_pct"], "95.9%", (0, 7), "center", "bottom", COLORS["naive"], False),
            (0, runs["sweep_045_guardtune"]["joint_slo_pct"], "92.4%", (10, 0), "left", "center", paired_edge(COLORS["guardtune"]), True),
            (0, runs["sweep_045_rule"]["joint_slo_pct"], "89.3%", (10, -7), "left", "top", COLORS["rule"], False),
            (0, runs["sweep_045_fixed"]["joint_slo_pct"], "80.9%", (0, -10), "center", "top", COLORS["fixed"], False),
            # High Load (x=1)
            (1, runs["sweep_065_guardtune"]["joint_slo_pct"], "80.1% (#1)", (0, 8), "center", "bottom", paired_edge(COLORS["guardtune"]), True),
            (1, runs["sweep_065_fixed"]["joint_slo_pct"], "75.9%", (10, 2), "left", "bottom", COLORS["fixed"], False),
            (1, runs["sweep_065_naive"]["joint_slo_pct"], "70.9%", (10, -1), "left", "center", COLORS["naive"], False),
            (1, runs["sweep_065_rule"]["joint_slo_pct"], "69.3%", (0, -11), "center", "top", COLORS["rule"], False),
            # Overload (x=2) — cleanly right-aligned with generous right margin
            (2, runs["sweep_080_fixed"]["joint_slo_pct"], "39.2%", (9, 4), "left", "bottom", COLORS["fixed"], False),
            (2, runs["sweep_080_guardtune"]["joint_slo_pct"], "35.2%", (9, -3), "left", "top", paired_edge(COLORS["guardtune"]), True),
            (2, runs["sweep_080_rule"]["joint_slo_pct"], "21.3%", (9, 4), "left", "bottom", COLORS["rule"], False),
            (2, runs["sweep_080_naive"]["joint_slo_pct"], "20.3%", (9, -5), "left", "top", COLORS["naive"], False),
        ]
        for xi, yi, txt, (dx, dy), ha, va, col, bold in ann_a:
            t = ax1.annotate(
                txt, xy=(xi, yi), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=7.2 if bold else 6.9, color=col,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.80),
                zorder=7,
            )
            tag_bold(t) if bold else tag_regular(t)

        # Vertical gap callout on left side of x=2 (clean open space!)
        ax1.annotate(
            "", xy=(1.94, 34.5), xytext=(1.94, 22.0),
            arrowprops=dict(arrowstyle="<->", color=paired_edge(COLORS["guardtune"]), lw=1.05),
            zorder=7,
        )
        t_gap = ax1.text(
            1.88, 28.2, "+14–15 pp vs.\nRule / Naive",
            ha="right", va="center", fontsize=6.9, color=paired_edge(COLORS["guardtune"]),
            bbox=WHITE_PILL, zorder=7,
        )
        tag_bold(t_gap)

        ax1.set_xlim(-0.28, 2.46)
        ax1.set_ylim(8, 106)
        ax1.set_xticks(x, x_labels)
        ax1.set_ylabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "y")
        ax1.set_title("(a)  Joint SLO Across Arrival Pressure", loc="left", pad=6, fontweight="bold", color=INK)

        # ---- Panel (b): Tail Risk Objective J2 (log scale) ----
        ax2.set_yscale("log")
        for key, label, col, mk, ls, lw, ms in methods:
            ys = [runs[f"sweep_{t}_{key}"]["j2"] for t in tiers]
            z = 6 if key == "guardtune" else 4
            ax2.plot(
                x, ys, color=col, marker=mk, linestyle=ls, linewidth=lw,
                markersize=ms, markeredgecolor="white", markeredgewidth=0.65,
                zorder=z,
            )

        ann_b = [
            # Moderate
            (0, runs["sweep_045_rule"]["j2"], "1.32", (0, 7), "center", "bottom", COLORS["rule"], False),
            (0, runs["sweep_045_guardtune"]["j2"], "0.78 (#1)", (0, -10), "center", "top", paired_edge(COLORS["guardtune"]), True),
            # High Load
            (1, runs["sweep_065_rule"]["j2"], "5.95", (0, 7), "center", "bottom", COLORS["rule"], False),
            (1, runs["sweep_065_naive"]["j2"], "3.44", (9, 1), "left", "center", COLORS["naive"], False),
            (1, runs["sweep_065_guardtune"]["j2"], "2.30", (-10, 4), "right", "bottom", paired_edge(COLORS["guardtune"]), True),
            (1, runs["sweep_065_fixed"]["j2"], "1.97", (0, -10), "center", "top", COLORS["fixed"], False),
            # Overload — cleanly right-aligned
            (2, runs["sweep_080_naive"]["j2"], "62.9\n(P95 98s!)", (9, 0), "left", "center", COLORS["naive"], True),
            (2, runs["sweep_080_rule"]["j2"], "32.9\n(P95 54s)", (9, -2), "left", "center", COLORS["rule"], False),
            (2, runs["sweep_080_guardtune"]["j2"], "12.2", (9, 3), "left", "bottom", paired_edge(COLORS["guardtune"]), True),
            (2, runs["sweep_080_fixed"]["j2"], "11.0", (9, -6), "left", "top", COLORS["fixed"], False),
        ]
        for xi, yi, txt, (dx, dy), ha, va, col, bold in ann_b:
            t = ax2.annotate(
                txt, xy=(xi, yi), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=7.0 if bold else 6.8, color=col,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.82),
                zorder=7,
            )
            tag_bold(t) if bold else tag_regular(t)

        # Highlight 5.2x lower tail risk cleanly in upper-left open area of panel (b)
        ax2.annotate(
            "5.2× lower $J_2$ than Naive LLM\n(Watchdog reverts to safe ceiling)",
            xy=(1.94, 34.0), xytext=(0.45, 56.0),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["guardtune"]), lw=1.0, connectionstyle="arc3,rad=-0.12"),
            fontsize=6.8, color=paired_edge(COLORS["guardtune"]), ha="center", va="center",
            bbox=WHITE_PILL, zorder=7,
        )

        ax2.set_xlim(-0.28, 2.66)
        ax2.set_ylim(0.38, 125)
        ax2.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
        ax2.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax2.set_xticks(x, x_labels)
        ax2.set_ylabel(r"Tail Latency Objective $J_2$ (↓, log scale)")
        clean_axes(ax2, "y")
        ax2.set_title(r"(b)  Tail Risk $J_2$ Under Overload", loc="left", pad=6, fontweight="bold", color=INK)

        # Shared top legend
        handles = [
            Line2D([0], [0], color=col, marker=mk, ls=ls, lw=lw, markersize=ms,
                   markeredgecolor="white", markeredgewidth=0.6, label=label)
            for _, label, col, mk, ls, lw, ms in methods
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
            ncol=4, frameon=False, fontsize=7.8, columnspacing=1.3,
        )

        fig.subplots_adjust(left=0.075, right=0.985, top=0.835, bottom=0.175)
        save_both(fig, "fig11_load_concurrency_sweep")


def make_fig12_cross_config():
    runs = D["runs"]
    adv_fx = runs["xconfig_adv_lpm_fixed"]
    adv_gt = runs["xconfig_adv_lpm_guardtune"]
    s50_fx = runs["xconfig_slo50_fixed"]
    s50_gt = runs["xconfig_slo50_guardtune"]

    with paper_style(font="serif", font_size=8.6):
        fig = new_figure(width_mm=183, height_mm=84)
        gs = GridSpec(1, 2, figure=fig, wspace=0.30)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        # ---- Panel (a): Adverse Initial Config (LPM + 2048 Start) ----
        # Grouped metrics: Joint SLO (%) on left axis, TTFT P95 (s) on right twin axis?
        # Even cleaner: two crisp side-by-side metric pairs normalized or clean twin-free subplots!
        # Let's use clean twin-free: Panel (a) = Adverse Start (Joint SLO + TTFT P95 annotation box),
        # Wait: even better -> 1x3 GridSpec!
        # (a) Adverse Start: Joint SLO (%)   (b) Adverse Start: TTFT P95 (s)   (c) Tight 50ms SLO: Decode Tail (TPOT P90 & ITL P99)
        plt.close(fig)

    with paper_style(font="serif", font_size=8.5):
        fig = new_figure(width_mm=183, height_mm=80)
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.35], wspace=0.34)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])

        # (a) Adverse Start (LPM+2048): Joint SLO (%)
        vals_a = [adv_fx["joint_slo_pct"], adv_gt["joint_slo_pct"]]
        cols_2 = [COLORS["fixed"], COLORS["guardtune"]]
        b1 = ax1.bar([0, 1], vals_a, width=0.52, zorder=3)
        style_bars(b1, cols_2)
        for i, v in enumerate(vals_a):
            t = ax1.text(i, v + 0.5, f"{v:.2f}%", ha="center", va="bottom",
                         fontsize=7.6, color=paired_edge(cols_2[i]) if i == 1 else INK)
            tag_bold(t) if i == 1 else tag_regular(t)
        # Bracket +5.30 pp ***
        yb = max(vals_a) + 2.8
        ax1.plot([0, 0, 1, 1], [yb - 0.6, yb, yb, yb - 0.6], color=INK, lw=0.85)
        tb = ax1.text(0.5, yb + 0.35, "+5.30 pp\n($p = 2.2\\times 10^{-13}$)", ha="center", va="bottom",
                      fontsize=6.9, color=paired_edge(COLORS["guardtune"]))
        tag_bold(tb)

        ax1.set_xlim(-0.55, 1.55)
        ax1.set_ylim(60, 82)
        ax1.set_xticks([0, 1], ["Fixed\nLPM-2048", "GuardTune\n(Self-Heals)"])
        ax1.set_ylabel("Joint SLO Attainment (% ↑)")
        clean_axes(ax1, "y")
        ax1.set_title("(a)  Adverse Start: Joint SLO", loc="left", pad=6, fontweight="bold", color=INK)

        # (b) Adverse Start (LPM+2048): TTFT P95 (s) & J2
        vals_b = [adv_fx["ttft_ms"]["p95"] / 1000.0, adv_gt["ttft_ms"]["p95"] / 1000.0]
        b2 = ax2.bar([0, 1], vals_b, width=0.52, zorder=3)
        style_bars(b2, cols_2)
        for i, v in enumerate(vals_b):
            lbl = f"{v:.2f} s\n(-41%)" if i == 1 else f"{v:.2f} s"
            t = ax2.text(i, v + 0.6, lbl, ha="center", va="bottom",
                         fontsize=7.5, color=paired_edge(cols_2[i]) if i == 1 else INK)
            tag_bold(t) if i == 1 else tag_regular(t)
        ax2.annotate(
            "", xy=(0.86, vals_b[1] + 4.8), xytext=(0.14, vals_b[0] - 0.8),
            arrowprops=dict(arrowstyle="->", color=paired_edge(COLORS["guardtune"]), lw=1.1, connectionstyle="arc3,rad=-0.16"),
        )
        ax2.set_xlim(-0.55, 1.55)
        ax2.set_ylim(0, 26.0)
        ax2.set_xticks([0, 1], ["Fixed\nLPM-2048", "GuardTune\n(Self-Heals)"])
        ax2.set_ylabel("Prefill Tail: TTFT P95 (s ↓)")
        clean_axes(ax2, "y")
        ax2.set_title("(b)  Adverse Start: Tail Relief", loc="left", pad=6, fontweight="bold", color=INK)

        # (c) Tight Decode SLO (50 ms): TPOT P90 & ITL P99 grouped bars
        gx = np.array([0.0, 1.0])
        w = 0.32
        fx_vals = [s50_fx["tpot_ms"]["p90"], s50_fx["itl_ms"]["p99"]]
        gt_vals = [s50_gt["tpot_ms"]["p90"], s50_gt["itl_ms"]["p99"]]
        b3_fx = ax3.bar(gx - w / 2, fx_vals, width=w, zorder=3, label="Fixed HRRN-8192")
        b3_gt = ax3.bar(gx + w / 2, gt_vals, width=w, zorder=3, label="GuardTune (Auto-Targets 2048)")
        style_bars(b3_fx, [COLORS["fixed"], COLORS["fixed"]])
        style_bars(b3_gt, [COLORS["guardtune"], COLORS["guardtune"]])

        for i in range(2):
            t1 = ax3.text(gx[i] - w / 2, fx_vals[i] + 3.0, f"{fx_vals[i]:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK)
            tag_regular(t1)
            pct = (gt_vals[i] / fx_vals[i] - 1.0) * 100.0
            t2 = ax3.text(gx[i] + w / 2, gt_vals[i] + 3.0, f"{gt_vals[i]:.1f}\n({pct:+.0f}%)", ha="center", va="bottom",
                          fontsize=7.2, color=paired_edge(COLORS["guardtune"]))
            tag_bold(t2)

        ax3.axhline(50.0, color="#64748B", ls="--", lw=0.95, zorder=2)
        t50 = ax3.text(1.48, 52.5, "50 ms SLO", fontsize=6.7, color="#475569", ha="right", va="bottom", bbox=WHITE_PILL)
        tag_regular(t50)

        ax3.set_xlim(-0.55, 1.55)
        ax3.set_ylim(0, 198)
        ax3.set_xticks(gx, ["TPOT P90", "ITL P99"])
        ax3.set_ylabel("Decode Latency (ms ↓)")
        clean_axes(ax3, "y")
        ax3.set_title("(c)  Tight 50 ms SLO: Decode Tail", loc="left", pad=6, fontweight="bold", color=INK)

        # Shared top legend
        handles = [
            mpl.patches.Patch(facecolor=light_fill(COLORS["fixed"], 0.22), edgecolor=paired_edge(COLORS["fixed"]), lw=1.2, label="Fixed Initial Config"),
            mpl.patches.Patch(facecolor=light_fill(COLORS["guardtune"], 0.22), edgecolor=paired_edge(COLORS["guardtune"]), lw=1.2, label="GuardTune (Ours)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=2, frameon=False, fontsize=7.9)

        fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.17)
        save_both(fig, "fig12_cross_config_adaptation")


if __name__ == "__main__":
    make_fig11_load_sweep()
    make_fig12_cross_config()
